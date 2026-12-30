//! Motion-compensated chroma synthesis. All correspondence is measured on
//! source lightness. A painted guide may have completely different lighting.
use crate::color_scopes::{reserve_budget, BudgetLease, Frame};
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub saturation: f64,
    pub reference_strength: f64,
    pub propagation: f64,
    pub scene_threshold: f64,
    pub tolerance: f64,
    pub search_radius: usize,
    pub patch_radius: usize,
    pub workers: usize,
}

impl Settings {
    pub fn validate(&self) -> R<()> {
        for (key, value) in [
            ("propagation", self.propagation),
            ("reference_strength", self.reference_strength),
            ("scene_threshold", self.scene_threshold),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        if !self.saturation.is_finite() || self.saturation < 0.0 {
            return Err("saturation must be finite and nonnegative".into());
        }
        if !self.tolerance.is_finite() || self.tolerance <= 0.0 {
            return Err("tolerance must be positive and finite".into());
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
}

pub fn checkpoint(stop: &AtomicBool) -> R<()> {
    if stop.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
        Err("Colorization cancelled".into())
    } else {
        Ok(())
    }
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|e| format!("Colorization buffer: {e}"))?;
    data.resize(len, T::default());
    Ok(data)
}

/// Partition samples, including single-row panoramas, in a fixed order.
/// Explicit counts are independent of the system's automatic concurrency.
fn parallel<T: Send>(
    data: &mut [T],
    workers: usize,
    stop: &AtomicBool,
    compute: impl Fn(usize) -> T + Sync,
) -> R<()> {
    checkpoint(stop)?;
    let len = data.len();
    let work = |start: usize, band: &mut [T]| -> R<()> {
        for (j, out) in band.iter_mut().enumerate() {
            checkpoint(stop)?;
            *out = compute(start + j);
        }
        Ok(())
    };
    if workers == 1 {
        return work(0, data);
    }
    thread::scope(|scope| {
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(workers)
            .map_err(|e| format!("Worker allocation: {e}"))?;
        let mut tail = data;
        let mut start = 0;
        for i in 0..workers {
            checkpoint(stop)?;
            let n = len / workers + usize::from(i < len % workers);
            let (band, rest) = tail.split_at_mut(n);
            tail = rest;
            let run = &work;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || run(start, band))
                    .map_err(|e| format!("Cannot start colorization worker: {e}"))?,
            );
            start += n;
        }
        for handle in handles {
            handle.join().map_err(|_| "Colorization worker stopped")??;
        }
        Ok(())
    })
}

fn geometry(frame: &Frame) -> R<usize> {
    let n = frame
        .width
        .checked_mul(frame.height)
        .ok_or("Picture dimensions overflow")?;
    if n == 0
        || [frame.red.len(), frame.green.len(), frame.blue.len()]
            .iter()
            .any(|&v| v != n)
        || frame.alpha.as_ref().is_some_and(|a| a.len() != n)
    {
        return Err("Colorization needs complete picture planes".into());
    }
    Ok(n)
}

fn light(frame: &Frame, i: usize, w: [f64; 3]) -> f64 {
    (w[0] * f64::from(frame.red[i])
        + w[1] * f64::from(frame.green[i])
        + w[2] * f64::from(frame.blue[i]))
        / 65535.0
}

// R' - Y' and B' - Y'. Store unscaled differences so saturation is applied
// exactly once, regardless of how many frames inherit a color.
#[derive(Clone, Copy, Default)]
struct Chroma {
    red: f32,
    blue: f32,
}

impl Chroma {
    fn mix(self, other: Self, share: f64) -> Self {
        let t = share as f32;
        Self {
            red: self.red + (other.red - self.red) * t,
            blue: self.blue + (other.blue - self.blue) * t,
        }
    }

    fn rgb(self, y: f64, w: [f64; 3], saturation: f64, deep: bool) -> [u16; 3] {
        let (r, b) = (self.red as f64, self.blue as f64);
        let d = [r, -(w[0] * r + w[2] * b) / w[1], b];
        // Intersect the ray with the RGB cube before rounding. Clipping
        // individual channels here would change both hue and luminance.
        let mut gain = saturation;
        for delta in d {
            if delta > 0.0 {
                gain = gain.min((1.0 - y) / delta);
            } else if delta < 0.0 {
                gain = gain.min(-y / delta);
            }
        }
        let peak = if deep { 65535.0 } else { 255.0 };
        let mut codes = d.map(|delta| ((y + gain * delta) * peak).round().clamp(0.0, peak));
        // Minimize quantization error in the dominant channel as well.
        codes[1] = ((y * peak - w[0] * codes[0] - w[2] * codes[2]) / w[1])
            .round()
            .clamp(0.0, peak);
        codes.map(|v| v as u16 * if deep { 1 } else { 257 })
    }
}

#[derive(Clone, Copy, Default)]
struct Point {
    y: f32,
    coverage: f32,
    color: Chroma,
}

/// A source luminance plane paired with a color field. Alpha on a guide is
/// confidence, never a replacement for the source's own alpha.
pub struct Reference {
    width: usize,
    height: usize,
    points: Vec<Point>,
    _memory: BudgetLease,
}

impl Reference {
    fn plane(source: &Frame, workers: usize, stop: &AtomicBool) -> R<Self> {
        let n = geometry(source)?;
        let memory = reserve_budget((n as u64).saturating_mul(size_of::<Point>() as u64))?;
        let mut points = buffer(n)?;
        let weights = source.weights();
        parallel(&mut points, workers, stop, |i| Point {
            y: light(source, i, weights) as f32,
            coverage: source
                .alpha
                .as_ref()
                .map_or(1.0, |alpha| alpha[i] as f32 / 65535.0),
            color: Chroma::default(),
        })?;
        Ok(Self {
            width: source.width,
            height: source.height,
            points,
            _memory: memory,
        })
    }

    /// Align a colored image to a source presentation frame. Resample only
    /// chroma, using alpha-weighted bilinear interpolation at pixel centers.
    pub fn new(source: &Frame, painted: &Frame, settings: Settings, stop: &AtomicBool) -> R<Self> {
        geometry(painted)?;
        let workers = settings.worker_count();
        let mut layer = Self::plane(source, workers, stop)?;
        let weights = painted.weights();
        let axis = |pos: usize, from: usize, to: usize| {
            let p =
                ((pos as f64 + 0.5) * from as f64 / to as f64 - 0.5).clamp(0.0, (from - 1) as f64);
            [
                (p as usize, 1.0 - p.fract()),
                ((p as usize + 1).min(from - 1), p.fract()),
            ]
        };
        let mut visible = false;
        for (i, point) in layer.points.iter_mut().enumerate() {
            checkpoint(stop)?;
            let mut sum = [0.0; 3];
            for (row, dy) in axis(i / source.width, painted.height, source.height) {
                for (col, dx) in axis(i % source.width, painted.width, source.width) {
                    let j = row * painted.width + col;
                    let weight = dx
                        * dy
                        * painted
                            .alpha
                            .as_ref()
                            .map_or(1.0, |a| f64::from(a[j]) / 65535.0);
                    let y = light(painted, j, weights);
                    sum[0] += weight * (f64::from(painted.red[j]) / 65535.0 - y);
                    sum[1] += weight * (f64::from(painted.blue[j]) / 65535.0 - y);
                    sum[2] += weight;
                }
            }
            if point.coverage > 0.0 {
                point.coverage = sum[2] as f32;
            }
            if point.coverage > 0.0 {
                point.color = Chroma {
                    red: (sum[0] / sum[2]) as f32,
                    blue: (sum[1] / sum[2]) as f32,
                };
                visible |= point.color.red.abs().max(point.color.blue.abs()) > f32::EPSILON;
            }
        }
        if !visible {
            return Err("The reference frame contains no visible color".into());
        }
        Ok(layer)
    }

    fn cross(&self, i: usize, radius: usize) -> [f32; 4] {
        let x = i % self.width;
        let y = i / self.width;
        let neighbors = [
            i - x.min(radius),
            i + (self.width - 1 - x).min(radius),
            i - y.min(radius) * self.width,
            i + (self.height - 1 - y).min(radius) * self.width,
        ];
        neighbors.map(|j| {
            if self.points[j].coverage > 0.0 {
                self.points[j].y
            } else {
                self.points[i].y
            }
        })
    }

    /// Soft, overlapping material priors. Smooth bright upper regions favor
    /// sky, rough midtones favor foliage, diffuse surfaces favor ochre and
    /// skin tones. Local contrast softens boundaries and specular highlights.
    fn automatic(&self, i: usize, radius: usize, tolerance: f64) -> Chroma {
        let l = self.points[i].y;
        let mut weight = 1.0;
        let mut local = l;
        let mut texture = 0.0;
        let affinity = |d: f32| (1.0 / (1.0 + (f64::from(d) / tolerance).powi(2))) as f32;
        for spacing in [radius, radius.saturating_mul(3)] {
            let cross = self.cross(i, spacing);
            for n in cross {
                let share = affinity(l - n);
                local += n * share;
                weight += share;
            }
            // Opposite slopes of a linear ramp cancel. A one-sided step
            // is an edge, whereas a peak or valley has support on both
            // sides, even when the local contrast is high.
            for [a, b] in [[cross[0], cross[1]], [cross[2], cross[3]]] {
                let (u, v) = (a - l, b - l);
                let ridge = if u * v > 0.0 {
                    u.abs().min(v.abs())
                } else {
                    0.0
                };
                let bend = (u + v).abs() * 0.5 * affinity(u.abs().max(v.abs()));
                texture += ridge.max(bend).sqrt();
            }
        }
        let tone = local / weight;
        let elevation = 1.0 - (i / self.width) as f32 / self.height as f32;
        let detail = texture.min(1.0);
        let smooth = |v: f32| {
            let t = v.clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let sky = smooth((tone - 0.42) * 3.0) * (0.32 + 0.68 * elevation) * (1.0 - detail);
        let leaf = smooth(detail) * (1.0 - smooth((tone - 0.55) * 3.0)) * (1.0 - 0.5 * elevation);
        let base = Chroma {
            red: -0.055,
            blue: 0.086,
        }
        .mix(
            Chroma {
                red: 0.138,
                blue: -0.103,
            },
            smooth((tone - 0.11) * 3.6) as f64,
        )
        .mix(
            Chroma {
                red: -0.070,
                blue: -0.155,
            },
            leaf as f64,
        )
        .mix(
            Chroma {
                red: -0.144,
                blue: 0.152,
            },
            sky as f64,
        );
        Chroma::default().mix(base, f64::from(4.0 * tone * (1.0 - tone)))
    }

    /// Backward, coarse-to-fine patch search. The zero displacement wins
    /// exact ties, so static textures and flats do not crawl. Both the local
    /// level and the four neighboring gradients participate in the cost.
    fn correspondence(&self, i: usize, other: &Self, settings: &Settings) -> (Point, f64) {
        let y = self.points[i].y;
        let patch = self.cross(i, settings.patch_radius);
        let cost = |j: usize| {
            let target = other.points[j];
            if target.coverage == 0.0 {
                return f32::INFINITY;
            }
            let around = other.cross(j, settings.patch_radius);
            let mut error = 0.0;
            for k in 0..4 {
                error += ((patch[k] - y) - (around[k] - target.y)).abs();
            }
            (y - target.y).abs() + error / 8.0
        };
        let mut best = i;
        let mut error = cost(i);
        let radius = settings.search_radius.min(self.width.max(self.height) - 1);
        if radius != 0 && f64::from(error) > settings.tolerance / 8.0 {
            let (x, row) = (i % self.width, i / self.width);
            let mut step = 1usize << radius.ilog2();
            while step != 0 && error > 0.0 {
                let (cx, cy) = (best % self.width, best / self.width);
                for ny in [cy.saturating_sub(step), cy, cy.saturating_add(step)] {
                    if ny >= self.height || ny.abs_diff(row) > radius {
                        continue;
                    }
                    for nx in [cx.saturating_sub(step), cx, cx.saturating_add(step)] {
                        if nx >= self.width || nx.abs_diff(x) > radius {
                            continue;
                        }
                        let j = ny * self.width + nx;
                        let e = cost(j);
                        if e < error
                            || (e == error
                                && nx.abs_diff(x) + ny.abs_diff(row)
                                    < (best % self.width).abs_diff(x)
                                        + (best / self.width).abs_diff(row))
                        {
                            best = j;
                            error = e;
                        }
                    }
                }
                step /= 2;
            }
        }
        let point = other.points[best];
        // A distant keyframe may show a completely different surface at
        // this coordinate. Give outliers no vote, or their small residual
        // weight will eventually overwrite a reliable motion track.
        let residual = f64::from(error) / settings.tolerance;
        let confidence = (1.0 - residual * residual).max(0.0).powi(2);
        (point, confidence)
    }
}

#[derive(Default, Debug)]
pub struct Statistics {
    pub frames: usize,
    pub cuts: usize,
    pub propagated_pixels: u64,
    pub max_luma_error: f64,
}

pub struct Colorizer {
    settings: Settings,
    history: Option<Reference>,
    pub stats: Statistics,
}

impl Colorizer {
    pub fn new(settings: Settings) -> R<Self> {
        settings.validate()?;
        Ok(Self {
            settings,
            history: None,
            stats: Statistics::default(),
        })
    }

    /// Process one display frame. A keyframe locks direct spatial alignment
    /// and resets recurrence. Each subsequent frame also consults the original
    /// guides, so an incorrect motion vector need not persist through a shot.
    pub fn apply(
        &mut self,
        frame: &mut Frame,
        references: &[(&Reference, f64)],
        keyframe: bool,
        stop: &AtomicBool,
    ) -> R<()> {
        let settings = self.settings;
        let workers = settings.worker_count();
        let mut current = Reference::plane(frame, workers, stop)?;
        let shape = (current.width, current.height);
        if references
            .iter()
            .any(|(r, weight)| (r.width, r.height) != shape || !(0.0..=1.0).contains(weight))
            || self
                .history
                .as_ref()
                .is_some_and(|h| (h.width, h.height) != shape)
        {
            return Err("Invalid reference weights or changing picture dimensions".into());
        }
        let cut = self.history.as_ref().is_some_and(|old| {
            let (distance, area) =
                current
                    .points
                    .iter()
                    .zip(&old.points)
                    .fold((0.0, 0.0), |(d, a), (p, q)| {
                        let share = f64::from(p.coverage.min(q.coverage));
                        (d + share * f64::from((p.y - q.y).abs()), a + share)
                    });
            area == 0.0 || distance > settings.scene_threshold * area
        });
        let history = self
            .history
            .as_ref()
            .filter(|_| !keyframe && !cut && settings.propagation > 0.0);
        let weights = frame.weights();
        let deep = frame.depth > 8;
        #[derive(Clone, Copy, Default)]
        struct Sample {
            color: Chroma,
            rgb: [u16; 3],
            inherited: bool,
        }
        let n = current.points.len();
        let _memory = reserve_budget((n as u64).saturating_mul(size_of::<Sample>() as u64))?;
        let mut result = buffer(n)?;
        parallel(&mut result, workers, stop, |i| {
            let automatic = current.automatic(i, settings.patch_radius, settings.tolerance);
            let mut contribution = 0.0;
            let mut guide = Chroma::default();
            for &(reference, weight) in references {
                let (point, confidence) = if keyframe {
                    (reference.points[i], 1.0)
                } else {
                    current.correspondence(i, reference, &settings)
                };
                let share = weight * confidence;
                if share > 0.0 && settings.reference_strength > 0.0 {
                    // Opacity sets paint strength, whereas correspondence
                    // controls how much to trust this frame over history.
                    let hint = automatic.mix(
                        point.color,
                        settings.reference_strength * f64::from(point.coverage),
                    );
                    contribution += share;
                    guide = guide.mix(hint, share / contribution);
                }
            }
            let guided = contribution.min(1.0);
            let mut inherited = false;
            let mut tracked = automatic;
            let mut color = automatic;
            if let Some(old) = history {
                let (prior, confidence) = current.correspondence(i, old, &settings);
                let reliable = confidence * f64::from(prior.coverage);
                let share = settings.propagation * reliable;
                // Keep a matched reference color separate from its display
                // mix. Reapplying the propagation slider to the stored hint
                // would make the paint fade exponentially as an object
                // moves beyond the original guide's search neighborhood.
                color = automatic.mix(prior.color, share);
                tracked = if !references.is_empty() && settings.reference_strength > 0.0 {
                    automatic.mix(prior.color, reliable)
                } else {
                    color
                };
                inherited = guided < 1.0 && share > 0.0 && current.points[i].coverage > 0.0;
            }
            // A direct match replaces its fraction of the temporal estimate.
            // Do not count the automatic fallback twice in uncertain areas.
            color = color.mix(guide, guided);
            Sample {
                color: tracked.mix(guide, guided),
                rgb: color.rgb(light(frame, i, weights), weights, settings.saturation, deep),
                inherited,
            }
        })?;
        checkpoint(stop)?;
        for (i, sample) in result.into_iter().enumerate() {
            let point = &mut current.points[i];
            if point.coverage == 0.0 {
                continue;
            }
            let before = light(frame, i, weights);
            [frame.red[i], frame.green[i], frame.blue[i]] = sample.rgb;
            point.color = sample.color;
            let error = (light(frame, i, weights) - before).abs();
            self.stats.max_luma_error = self.stats.max_luma_error.max(error);
            self.stats.propagated_pixels += u64::from(sample.inherited);
        }
        frame.depth = if deep { 16 } else { 8 };
        self.history = Some(current);
        self.stats.cuts += usize::from(cut);
        self.stats.frames += 1;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options() -> Settings {
        Settings {
            saturation: 1.0,
            propagation: 0.8,
            scene_threshold: 0.3,
            tolerance: 0.06,
            search_radius: 8,
            patch_radius: 2,
            reference_strength: 1.0,
            workers: 2,
        }
    }

    fn swatch(r: u16, g: u16, b: u16) -> Frame {
        let mut f = Frame::solid(1, 1, g).unwrap();
        f.red[0] = r;
        f.blue[0] = b;
        f
    }

    #[test]
    fn gamut_limits_keep_luma_and_transparency_at_extreme_gain() {
        for matrix in [1, 6, 9] {
            let mut f = Frame::new(257, 1).unwrap();
            f.matrix = Some(matrix);
            for i in 0..257 {
                let v = (i * 65535 / 256) as u16;
                [f.red[i], f.green[i], f.blue[i]] = [v; 3];
            }
            f.alpha = Some((0..257).map(|i| (i * 241) as u16).collect());
            f.red[0] = 77;
            let original = f.clone();
            let settings = Settings {
                saturation: f64::MAX,
                ..options()
            };
            let mut engine = Colorizer::new(settings).unwrap();
            engine
                .apply(&mut f, &[], false, &AtomicBool::new(false))
                .unwrap();
            assert_eq!(f.alpha, original.alpha);
            assert_eq!(f.red[0], 77);
            assert_eq!(f.red[256], 65535);
            assert_ne!(f.red[100], f.blue[100]);
            for i in 0..257 {
                let y = light(&original, i, f.weights());
                assert!((light(&f, i, f.weights()) - y).abs() * 65535.0 <= 0.50001);
            }
        }
    }

    #[test]
    fn automatic_uses_texture_and_preserves_flat_fields_over_time() {
        let stop = AtomicBool::new(false);
        let mut original = Frame::solid(48, 32, 30400).unwrap();
        for i in 0..original.red.len() {
            if i % 48 > 24 && i % 3 == 0 {
                [original.red[i], original.green[i], original.blue[i]] = [42777; 3];
            }
        }
        let mut engine = Colorizer::new(options()).unwrap();
        let mut first = original.clone();
        engine.apply(&mut first, &[], false, &stop).unwrap();
        assert_ne!(first.red[20], first.red[32]);
        let mut next = original;
        engine.apply(&mut next, &[], false, &stop).unwrap();
        assert_eq!(first, next);
        assert_eq!(engine.stats.propagated_pixels, 48 * 32);
    }

    #[test]
    fn flat_shadows_and_highlights_keep_their_hue_at_a_sharp_boundary() {
        let mut scene = Frame::solid(64, 2, 8000).unwrap();
        for i in 64..128 {
            [scene.red[i], scene.green[i], scene.blue[i]] = [58000; 3];
        }
        Colorizer::new(options())
            .unwrap()
            .apply(&mut scene, &[], false, &AtomicBool::new(false))
            .unwrap();
        for i in [32, 96] {
            assert!(scene.blue[i] > scene.red[i]);
        }
    }

    #[test]
    fn motion_transports_color_and_a_cut_discards_history() {
        let stop = AtomicBool::new(false);
        let patch = |start: usize| {
            let mut f = Frame::solid(48, 12, 14000).unwrap();
            for y in 3..9 {
                for x in start..start + 6 {
                    let p = y * 48 + x;
                    [f.red[p], f.green[p], f.blue[p]] = [39200; 3];
                }
            }
            f
        };
        let options = Settings {
            propagation: 1.0,
            ..options()
        };
        let mut source = patch(6);
        let mut painted = source.clone();
        for i in 0..source.red.len() {
            if source.red[i] == 39200 {
                painted.blue[i] = 65535;
                painted.red[i] = 11000;
            }
        }
        let reference = Reference::new(&source, &painted, options, &stop).unwrap();
        let mut engine = Colorizer::new(options).unwrap();
        engine
            .apply(&mut source, &[(&reference, 1.0)], true, &stop)
            .unwrap();
        let mut moved = patch(14);
        engine.apply(&mut moved, &[], false, &stop).unwrap();
        let center = 6 * 48 + 17;
        assert_eq!(moved.blue[center], source.blue[center - 8]);
        assert!(moved.blue[center] > moved.red[center] + 30000);
        let mut cut = Frame::solid(48, 12, 60000).unwrap();
        let mut fresh = cut.clone();
        engine.apply(&mut cut, &[], false, &stop).unwrap();
        Colorizer::new(options)
            .unwrap()
            .apply(&mut fresh, &[], false, &stop)
            .unwrap();
        assert_eq!(engine.stats.cuts, 1);
        assert_eq!(cut, fresh);
    }

    #[test]
    fn a_painted_subject_can_travel_beyond_the_search_radius_without_leaving_a_tint() {
        let stop = AtomicBool::new(false);
        let scene = |center: usize| {
            let mut frame = Frame::solid(96, 40, 24000).unwrap();
            for p in 0..frame.red.len() {
                if (p % 96).abs_diff(center).pow(2) + (p / 96).abs_diff(20).pow(2) < 13 * 13 {
                    [frame.red[p], frame.green[p], frame.blue[p]] = [42900; 3];
                }
            }
            frame
        };
        let first = scene(16);
        let mut paint = first.clone();
        for i in 0..first.red.len() {
            [paint.red[i], paint.green[i], paint.blue[i]] = if first.red[i] == 42900 {
                [63000, 34000, 11000]
            } else {
                [11000, 24000, 42000]
            };
        }
        let guide = Reference::new(&first, &paint, options(), &stop).unwrap();
        for propagation in [0.75, 1.0] {
            let mut engine = Colorizer::new(Settings {
                propagation,
                ..options()
            })
            .unwrap();
            for center in (16..=80).step_by(4) {
                let mut picture = scene(center);
                engine
                    .apply(&mut picture, &[(&guide, 1.0)], center == 16, &stop)
                    .unwrap();
                let chroma = |x: usize| {
                    let i = 20 * 96 + x;
                    i32::from(picture.red[i]) - i32::from(picture.blue[i])
                };
                assert!(
                    chroma(center) > 34000,
                    "subject at {center}: {}",
                    chroma(center)
                );
                if center >= 48 {
                    assert!(
                        chroma(16) < -15000,
                        "background at {center}: {}",
                        chroma(16)
                    );
                }
            }
        }
    }

    #[test]
    fn propagation_saturation_and_reference_opacity_are_independent() {
        let stop = AtomicBool::new(false);
        let settings = Settings {
            propagation: 1.0,
            saturation: 0.5,
            ..options()
        };
        let original = Frame::solid(8, 2, 31000).unwrap();
        let mut paint = swatch(65400, 2300, 6000);
        let guide = Reference::new(&original, &paint, settings, &stop).unwrap();
        let mut engine = Colorizer::new(settings).unwrap();
        let mut a = original.clone();
        engine.apply(&mut a, &[(&guide, 1.0)], true, &stop).unwrap();
        assert!(a.red[0] > a.blue[0]);
        for _ in 0..4 {
            let mut b = original.clone();
            engine.apply(&mut b, &[], false, &stop).unwrap();
            assert_eq!(b, a);
        }
        let mut still = original.clone();
        let mut zero = Colorizer::new(Settings {
            saturation: 0.0,
            ..settings
        })
        .unwrap();
        zero.apply(&mut still, &[(&guide, 1.0)], true, &stop)
            .unwrap();
        assert_eq!(still, original);
        // A half-transparent guide has the same strength as half the
        // reference slider. Repeated exact matches must not build opacity.
        paint.alpha = Some(vec![32768]);
        let partial = Reference::new(&original, &paint, settings, &stop).unwrap();
        let mut expected = original.clone();
        Colorizer::new(Settings {
            reference_strength: 32768.0 / 65535.0,
            ..settings
        })
        .unwrap()
        .apply(&mut expected, &[(&guide, 1.0)], true, &stop)
        .unwrap();
        for i in 0..5 {
            let mut picture = original.clone();
            engine
                .apply(&mut picture, &[(&partial, 1.0)], i == 0, &stop)
                .unwrap();
            assert_eq!(picture, expected);
        }
        paint.alpha = Some(vec![0]);
        assert!(Reference::new(&original, &paint, settings, &stop).is_err());
    }

    #[test]
    fn explicit_concurrency_includes_workers_beyond_host_count_and_one_row() {
        let automatic = Settings {
            workers: 0,
            ..options()
        };
        assert_eq!(
            automatic.worker_count(),
            crate::memory_budget::host_cpu_cores()
        );
        let workers = automatic.worker_count() + 1;
        let requested = Settings {
            workers,
            ..options()
        };
        let mut ids = vec![thread::current().id(); workers];
        let stop = AtomicBool::new(false);
        parallel(&mut ids, requested.worker_count(), &stop, |_| {
            thread::current().id()
        })
        .unwrap();
        assert_eq!(
            ids.into_iter()
                .collect::<std::collections::HashSet<_>>()
                .len(),
            workers
        );
        let mut a = Frame::solid(workers + 3, 1, 31744).unwrap();
        let mut b = a.clone();
        Colorizer::new(requested)
            .unwrap()
            .apply(&mut a, &[], false, &stop)
            .unwrap();
        Colorizer::new(Settings {
            workers: 1,
            ..options()
        })
        .unwrap()
        .apply(&mut b, &[], false, &stop)
        .unwrap();
        assert_eq!(a, b);
    }

    #[test]
    fn cancellation_and_bad_geometry_do_not_commit_a_frame() {
        let mut engine = Colorizer::new(options()).unwrap();
        let mut source = Frame::solid(12, 12, 30000).unwrap();
        let original = source.clone();
        assert!(engine
            .apply(&mut source, &[], false, &AtomicBool::new(true))
            .is_err());
        assert_eq!(source, original);
        source.green.pop();
        assert!(engine
            .apply(&mut source, &[], false, &AtomicBool::new(false))
            .is_err());
        assert_eq!(engine.stats.frames, 0);
    }
}
