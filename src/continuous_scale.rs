//! Continuous reconstruction of straight RGBA16 samples on a unit lattice.
//!
//! Each knot carries the value and two limited tangents of a local plane.
//! Tensor Hermite basis functions blend these planes into a C1 field (zero
//! twist). A request evaluates the field directly at the destination centres
//! or integrates it over the pixel cells. No intermediate raster is scaled.

use crate::hdr_color::TransferFunction;
use crate::memory_budget::{self, BudgetPolicy, DispatchLease};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    mpsc,
};
use std::thread;

type R<T> = Result<T, String>;
pub type Pixel = [u16; 4];
type Light = [f64; 4];

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub width: u32,
    pub height: u32,
    /// Fraction of the quintic edge residual in the cardinal basis.
    pub detail_strength: f64,
    pub antialiasing: bool,
    /// Zero follows the active CPU policy.
    pub workers: usize,
}

impl Settings {
    pub fn validate(self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err("Output width and height must be positive".into());
        }
        if !(0.0..=1.0).contains(&self.detail_strength) {
            return Err("detail_strength must be a fraction from 0 to 1".into());
        }
        Ok(())
    }
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        return Err("Continuous-scale upscaling cancelled".into());
    }
    Ok(())
}

fn buffer<T>(length: usize) -> R<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(length)
        .map_err(|e| format!("Cannot reserve reconstruction storage: {e}"))?;
    Ok(v)
}

#[derive(Clone, Copy, Debug)]
struct Tap {
    index: usize,
    value: f64,
    slope: f64,
}

#[derive(Clone, Copy)]
struct Axis {
    source: usize,
    step: f64,
    integrate: bool,
    detail: f64,
}

impl Axis {
    fn new(source: usize, dest: u32, settings: Settings) -> Self {
        Self {
            source,
            step: source as f64 / f64::from(dest),
            integrate: settings.antialiasing && source != dest as usize,
            detail: settings.detail_strength,
        }
    }

    fn max_taps(self) -> usize {
        // A footprint crosses at most ceil(step) + 1 intervals. A point
        // always fits in one interval, even on a heavily reduced axis.
        self.source.min(if self.integrate {
            self.step.ceil() as usize + 2
        } else {
            2
        })
    }

    // Right-hand value and both tangents. The quintic minus cubic residual
    // vanishes with its derivative at the endpoints. Sharing its correction
    // between the tangents makes it exactly zero on a linear ramp.
    fn basis(self, t: f64) -> [f64; 3] {
        let u = 1.0 - t;
        let edge = self.detail * 3.0 * t * t * u * u * (2.0 * t - 1.0);
        [
            t * t * (3.0 - 2.0 * t) + edge,
            t * u * u - 0.5 * edge,
            -u * t * t - 0.5 * edge,
        ]
    }

    fn weights(self, dst: usize, taps: &mut Vec<Tap>) {
        let centre = (dst as f64 + 0.5) * self.step - 0.5;
        let mut add = |index: usize, value: f64, slope: f64| {
            if let Some(last) = taps.last_mut().filter(|s| s.index == index) {
                last.value += value;
                last.slope += slope;
            } else if value != 0.0 || slope != 0.0 {
                taps.push(Tap {
                    index,
                    value,
                    slope,
                });
            }
        };
        let end = self.source - 1;
        if !self.integrate {
            let x = centre.clamp(0.0, end as f64);
            let i = x.floor() as usize;
            let [v, a, b] = self.basis(x - i as f64);
            add(i, 1.0 - v, a);
            add((i + 1).min(end), v, b);
            return;
        }

        // Split at every source knot, including on extreme reductions.
        // Three-point Gaussian quadrature is exact for this degree-five
        // polynomial and avoids subtracting nearly equal antiderivatives.
        let left = dst as f64 * self.step - 0.5;
        let right = (dst + 1) as f64 * self.step - 0.5;
        let span = right - left;
        if left < 0.0 {
            add(0, (right.min(0.0) - left) / span, 0.0);
        }
        let mut x = left.max(0.0);
        let stop = right.min(end as f64);
        while x < stop {
            let i = x.floor() as usize;
            let next = stop.min((i + 1) as f64);
            let mid = (x + next) * 0.5 - i as f64;
            let offset = (next - x) * 0.5 * (3.0_f64 / 5.0).sqrt();
            let lo = self.basis(mid - offset);
            let hi = self.basis(mid + offset);
            let centre = self.basis(mid);
            let weight = (next - x) / span;
            let integral = |k: usize| (5.0 * (lo[k] + hi[k]) + 8.0 * centre[k]) * weight / 18.0;
            let v = integral(0);
            add(i, weight - v, integral(1));
            add(i + 1, v, integral(2));
            x = next;
        }
        if right > end as f64 {
            add(end, (right - left.max(end as f64)) / span, 0.0);
        }
    }
}

#[derive(Clone, Copy)]
enum Curve {
    Signal(TransferFunction),
    Srgb,
    Linear,
}

impl Curve {
    fn new(transfer: Option<u16>) -> Self {
        match transfer {
            Some(1 | 6 | 14 | 15) => Self::Signal(TransferFunction::HighDefinition),
            Some(16) => Self::Signal(TransferFunction::PerceptualQuantiser),
            Some(18) => Self::Signal(TransferFunction::HybridLogarithmic),
            None | Some(13) => Self::Srgb,
            _ => Self::Linear,
        }
    }

    fn decode(self, x: f64) -> f64 {
        match self {
            Self::Signal(curve) => curve.to_linear(x),
            Self::Srgb if x <= 0.04045 => x / 12.92,
            Self::Srgb => ((x + 0.055) / 1.055).powf(2.4),
            Self::Linear => x,
        }
    }

    fn encode(self, x: f64) -> f64 {
        match self {
            Self::Signal(curve) => curve.from_linear(x),
            Self::Srgb if x <= 0.0031308 => x * 12.92,
            Self::Srgb => 1.055 * x.powf(1.0 / 2.4) - 0.055,
            Self::Linear => x,
        }
    }
}

/// The harmonic mean keeps a tangent on the common side of two secants.
/// Opposite signs and plateaux have a stationary point at the knot.
fn tangent(a: f64, v: f64, b: f64) -> f64 {
    let l = v - a;
    let r = b - v;
    if l * r > 0.0 {
        2.0 * l * r / (l + r)
    } else {
        0.0
    }
}

/// Reusable geometry and transfer table. The only destination pixels in
/// flight are ordered row segments, one per worker plus the consumer's row.
pub struct Plan {
    source_width: usize,
    width: usize,
    height: usize,
    x: Vec<Tap>,
    ranges: Vec<usize>,
    y: Axis,
    curve: Curve,
    table: Vec<f64>,
    workers: usize,
    segments: usize,
    _lease: DispatchLease,
}

impl Plan {
    pub fn new(
        source: (usize, usize),
        transfer: Option<u16>,
        settings: Settings,
        policy: &BudgetPolicy,
        cancel: &AtomicBool,
    ) -> R<Self> {
        check(cancel)?;
        settings.validate()?;
        let (sw, sh) = source;
        if sw == 0
            || sh == 0
            || sw.checked_mul(sh).is_none()
            || sw > u32::MAX as usize
            || sh > u32::MAX as usize
        {
            return Err("Invalid reconstruction source dimensions".into());
        }
        let width = settings.width as usize;
        let height = settings.height as usize;
        let workers = if settings.workers == 0 {
            memory_budget::auto_parallel_encodes(policy.mode, memory_budget::host_cpu_cores())
        } else {
            settings.workers
        };
        let segments = workers.div_ceil(height).min(width);
        height.checked_mul(segments).ok_or("Output grid overflow")?;
        let x_axis = Axis::new(sw, settings.width, settings);
        let y = Axis::new(sh, settings.height, settings);
        let xtaps = width
            .checked_mul(x_axis.max_taps())
            .ok_or("Horizontal footprint overflow")?;
        let bytes =
            (xtaps as u128 + x_axis.max_taps() as u128 + workers as u128 * y.max_taps() as u128)
                * size_of::<Tap>() as u128
                + (width as u128 + 1) * size_of::<usize>() as u128
                + 65536 * size_of::<f64>() as u128
                + ((workers as u128 + 1) * width.div_ceil(segments) as u128 + width as u128)
                    * size_of::<Pixel>() as u128
                + workers as u128 * size_of::<mpsc::Receiver<R<Vec<Pixel>>>>() as u128;
        let _lease = memory_budget::reserve_dispatch(
            policy,
            u64::try_from(bytes).map_err(|_| "Reconstruction memory size overflow")?,
            None,
        )?;
        let curve = Curve::new(transfer);
        let mut table = buffer(65536)?;
        table.extend((0..=u16::MAX).map(|v| curve.decode(f64::from(v) / 65535.0)));
        let mut x = buffer(xtaps)?;
        let mut ranges = buffer(width + 1)?;
        let mut taps = buffer(x_axis.max_taps())?;
        for col in 0..width {
            check(cancel)?;
            ranges.push(x.len());
            // Never combine taps across a pixel boundary.
            taps.clear();
            x_axis.weights(col, &mut taps);
            x.extend_from_slice(&taps);
        }
        ranges.push(x.len());
        Ok(Self {
            source_width: sw,
            width,
            height,
            x,
            ranges,
            y,
            curve,
            table,
            workers,
            segments,
            _lease,
        })
    }

    pub fn workers(&self) -> usize {
        self.workers
    }

    fn pixel(&self, source: &impl Fn(usize) -> Pixel, x: usize, rows: &[Tap]) -> Pixel {
        let columns = &self.x[self.ranges[x]..self.ranges[x + 1]];
        if rows.len() == 1 && columns.len() == 1 {
            return source(rows[0].index * self.source_width + columns[0].index);
        }
        let light = |i| -> Light {
            let [r, g, b, alpha] = source(i);
            let a = f64::from(alpha) / 65535.0;
            [
                self.table[r as usize] * a,
                self.table[g as usize] * a,
                self.table[b as usize] * a,
                a,
            ]
        };
        let mut sum = [0.0; 4];
        let w = self.source_width;
        for row in rows {
            for col in columns {
                let i = row.index * w + col.index;
                let c = light(i);
                let dx = col.slope * row.value;
                let dy = row.slope * col.value;
                let weight = col.value * row.value;
                for k in 0..4 {
                    sum[k] += weight * c[k];
                }
                if dx != 0.0 && col.index > 0 && col.index + 1 < w {
                    let (a, b) = (light(i - 1), light(i + 1));
                    for k in 0..4 {
                        sum[k] += dx * tangent(a[k], c[k], b[k]);
                    }
                }
                if dy != 0.0 && row.index > 0 && row.index + 1 < self.y.source {
                    let (a, b) = (light(i - w), light(i + w));
                    for k in 0..4 {
                        sum[k] += dy * tangent(a[k], c[k], b[k]);
                    }
                }
            }
        }
        let alpha = (sum[3] * 65535.0).round() as u16;
        if alpha == 0 {
            return [0; 4];
        }
        let rgb =
            |v: f64| (self.curve.encode((v / sum[3]).clamp(0.0, 1.0)) * 65535.0).round() as u16;
        [rgb(sum[0]), rgb(sum[1]), rgb(sum[2]), alpha]
    }

    /// Read straight samples by source index and emit rows in raster order.
    /// Rendezvous channels provide backpressure even if the encoder stalls.
    /// Dropping the receivers releases all workers on any failure.
    pub fn render(
        &self,
        source: impl Fn(usize) -> Pixel + Sync,
        cancel: &AtomicBool,
        mut write: impl FnMut(usize, &[Pixel]) -> R<()>,
    ) -> R<()> {
        check(cancel)?;
        let jobs = self.height * self.segments;
        thread::scope(|scope| {
            let mut lanes = buffer(self.workers)?;
            let source = &source;
            for worker in 0..self.workers {
                check(cancel)?;
                let (send, recv) = mpsc::sync_channel(0);
                lanes.push(recv);
                thread::Builder::new()
                    .spawn_scoped(scope, move || {
                        let work = || -> R<()> {
                            let mut rows = buffer(self.y.max_taps())?;
                            for job in (worker..jobs).step_by(self.workers) {
                                check(cancel)?;
                                let segment = job % self.segments;
                                let start = segment * self.width / self.segments;
                                let end = (segment + 1) * self.width / self.segments;
                                rows.clear();
                                self.y.weights(job / self.segments, &mut rows);
                                let mut pixels = buffer(end - start)?;
                                for x in start..end {
                                    check(cancel)?;
                                    pixels.push(self.pixel(source, x, &rows));
                                }
                                if send.send(Ok(pixels)).is_err() {
                                    break;
                                }
                            }
                            Ok(())
                        };
                        if let Err(e) = work() {
                            let _ = send.send(Err(e));
                        }
                    })
                    .map_err(|e| format!("Cannot start {} scaling workers: {e}", self.workers))?;
            }
            let mut row = buffer(self.width)?;
            for job in 0..jobs {
                check(cancel)?;
                let part = lanes[job % self.workers]
                    .recv()
                    .map_err(|_| "Scaling worker stopped")??;
                row.extend_from_slice(&part);
                if job % self.segments == self.segments - 1 {
                    check(cancel)?;
                    write(job / self.segments, &row)?;
                    row.clear();
                }
            }
            check(cancel)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn settings(width: u32, height: u32) -> Settings {
        Settings {
            width,
            height,
            detail_strength: 0.6,
            antialiasing: true,
            workers: 3,
        }
    }

    fn render(sw: usize, pixels: &[Pixel], s: Settings) -> Vec<Pixel> {
        let stop = AtomicBool::new(false);
        let p = Plan::new(
            (sw, pixels.len() / sw),
            Some(8),
            s,
            &memory_budget::shared_system_policy(),
            &stop,
        )
        .unwrap();
        let mut output = vec![];
        p.render(
            |i| pixels[i],
            &stop,
            |y, row| {
                assert_eq!(output.len(), y * s.width as usize);
                output.extend_from_slice(row);
                Ok(())
            },
        )
        .unwrap();
        output
    }

    #[test]
    fn exact_knots_linear_interior_and_nonuniform_scale() {
        let pixels: Vec<_> = (0..49)
            .map(|i| [1000 + i % 7 * 511, i / 7 * 1024, 311, 65535])
            .collect();
        assert_eq!(render(7, &pixels, settings(7, 7)), pixels);
        let resized = render(7, &pixels, settings(19, 11));
        for y in 3..8 {
            for x in 5..14 {
                let u = (x as f64 + 0.5) * 7.0 / 19.0 - 0.5;
                let v = (y as f64 + 0.5) * 7.0 / 11.0 - 0.5;
                assert_eq!(
                    resized[y * 19 + x],
                    [
                        (1000.0 + u * 511.0).round() as u16,
                        (v * 1024.0).round() as u16,
                        311,
                        65535
                    ]
                );
            }
        }
    }

    #[test]
    fn footprint_integrates_all_cells_and_detail_changes_the_transition() {
        let pixels: Vec<_> = (0..96)
            .map(|i| [if i % 2 == 0 { 0 } else { 65535 }, 63, 97, 65535])
            .collect();
        let mut s = settings(3, 1);
        let aa = render(96, &pixels, s);
        assert!(aa.iter().all(|p| p[0].abs_diff(32768) < 350));
        s.width = 7;
        let aa = render(96, &pixels, s);
        s.antialiasing = false;
        assert_ne!(aa, render(96, &pixels, s));
        let sharp = render(2, &pixels[..2], s);
        s.detail_strength = 0.0;
        let smooth = render(2, &pixels[..2], s);
        assert!(sharp[2][0] < smooth[2][0]);
        assert_eq!(sharp[3][0], smooth[3][0]);
    }

    #[test]
    fn premultiplication_excludes_hidden_colour_and_keeps_low_bits() {
        let input = [[65535, 0, 0, 0], [0, 12345, 302, 43211]];
        let result = render(2, &input, settings(15, 3));
        assert!(result.iter().any(|p| p[3] > 0 && p[3] < 43211));
        for p in result.iter().filter(|p| p[3] > 0) {
            assert_eq!(p[..3], [0, 12345, 302]);
        }
        let single = render(1, &input[1..], settings(8201, 1));
        assert!(single.iter().all(|pixel| pixel == &input[1]));
    }

    #[test]
    fn workers_are_deterministic_and_explicit_counts_survive_yolo() {
        let mut s = settings(87, 1);
        let policy = BudgetPolicy {
            mode: memory_budget::ResourceMode::Yolo,
            ..memory_budget::shared_system_policy()
        };
        for requested in [0, 1, 73] {
            s.workers = requested;
            let plan = Plan::new((2, 2), None, s, &policy, &AtomicBool::new(false)).unwrap();
            assert_eq!(
                plan.workers(),
                if requested == 0 {
                    memory_budget::host_cpu_cores()
                } else {
                    requested
                }
            );
        }
        let pixels: Vec<_> = (0..28).map(|i| [i * 1123, i, 100, 52321]).collect();
        let many = render(7, &pixels, s);
        s.workers = 1;
        assert_eq!(many, render(7, &pixels, s));
    }

    #[test]
    fn cancellation_and_writer_errors_release_waiting_workers() {
        for cancel in [true, false] {
            let stop = AtomicBool::new(false);
            let plan = Plan::new(
                (6, 5),
                None,
                settings(17, 200),
                &memory_budget::shared_system_policy(),
                &stop,
            )
            .unwrap();
            let error = plan
                .render(
                    |_| [123; 4],
                    &stop,
                    |y, _| {
                        assert_eq!(y, 0);
                        if cancel {
                            stop.store(true, Ordering::Release);
                            Ok(())
                        } else {
                            Err("write failed".into())
                        }
                    },
                )
                .unwrap_err();
            assert!(error.contains(if cancel { "cancelled" } else { "write failed" }));
        }
    }

    #[test]
    fn point_queries_only_admit_the_neighbouring_knots() {
        let mut s = settings(1, 1);
        s.antialiasing = false;
        s.workers = 1;
        let stop = AtomicBool::new(false);
        let p = Plan::new(
            (u32::MAX as usize, 1),
            Some(8),
            s,
            &memory_budget::shared_system_policy(),
            &stop,
        )
        .unwrap();
        p.render(
            |index| {
                assert_eq!(index, (u32::MAX / 2) as usize);
                [321, 654, 987, 65535]
            },
            &stop,
            |_, row| {
                assert_eq!(row, [[321, 654, 987, 65535]]);
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn invalid_geometry_and_nonfinite_detail_are_refused() {
        assert!(settings(0, 1).validate().is_err());
        for detail_strength in [-0.1, 1.01, f64::NAN, f64::INFINITY] {
            assert!(Settings {
                detail_strength,
                ..settings(1, 2)
            }
            .validate()
            .is_err());
        }
    }
}
