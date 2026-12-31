//! Signed clipping detection and model-based reconstruction of interleaved PCM.
//! The two shoulders of a peak always come from the original channel. See
//! docs/audio-declipping.md for the detection model and research references.
//!
//! Reconstruction goes beyond local interpolation: when the cubic Hermite
//! bridge's parabolic lower envelope dominates a run, the curve is replaced by
//! a discrete minimum-curvature (smoothing spline) solution through the real
//! shoulder samples, then refined against the clipping measurement model by an
//! active-set projection that keeps every repaired sample inside the observed
//! plateau and the documented lift bound. The bulk data loops run through
//! runtime-dispatched vector kernels with a portable scalar fallback.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

use crate::media_pipeline::compute::ConversionSchedule;

mod kernels;

pub use kernels::isa_label;

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    /// Magnitude in full-scale units for each polarity.
    pub threshold: f64,
    pub negative_threshold: f64,
    /// Fraction of the distance from a local maximum to its threshold
    /// included in a plateau. Zero requires identical samples.
    pub sensitivity: f64,
    pub min_run: usize,
    /// Soft bound on extrapolation relative to the observed plateau.
    pub max_lift_db: f64,
    pub headroom_db: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            threshold: 0.99,
            negative_threshold: 0.99,
            sensitivity: 0.0,
            min_run: 2,
            max_lift_db: 12.0,
            headroom_db: 1.0,
        }
    }
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        for (key, value) in [
            ("threshold", self.threshold),
            ("negative_threshold", self.negative_threshold),
        ] {
            if !(value > 0.0 && value.is_finite()) {
                return Err(format!("{key} must be a positive finite magnitude"));
            }
        }
        if !(0.0..=1.0).contains(&self.sensitivity) {
            return Err("sensitivity must be between 0 and 1".into());
        }
        if self.min_run == 0 {
            return Err("min_run must be at least one sample".into());
        }
        let lift = 10f64.powf(self.max_lift_db / 20.0);
        if !lift.is_finite() || lift <= 1.0 {
            return Err("max_lift_db must represent a positive finite peak lift".into());
        }
        if !(self.headroom_db >= 0.0 && 10f64.powf(-self.headroom_db / 20.0) > 0.0) {
            return Err("headroom_db must represent a nonnegative, finite attenuation".into());
        }
        Ok(())
    }
}

#[derive(Debug, Default, Clone, PartialEq)]
pub struct Statistics {
    pub positive_runs: usize,
    pub negative_runs: usize,
    pub clipped_samples: usize,
    pub repaired_samples: usize,
    pub unresolved_runs: usize,
    pub input_peak: f64,
    pub reconstructed_peak: f64,
    pub gain: f64,
    pub workers_used: usize,
}

#[derive(Default)]
struct Part {
    stats: Statistics,
    changes: Vec<(usize, f64)>,
    curve: Vec<f64>,
    values: Vec<f64>,
}

fn check(stop: &AtomicBool) -> Result<()> {
    if stop.load(Ordering::Relaxed) {
        return Err("Audio declipping cancelled".into());
    }
    Ok(())
}

struct Signal<'a> {
    pcm: &'a [f64],
    channels: usize,
    settings: Settings,
    lift: f64,
    stop: &'a AtomicBool,
    isa: kernels::Isa,
}

/// The reliable shoulder samples adjacent to one run, in polarity units. Run
/// sample j sits at node position j, so the shoulders anchor the continuation
/// at -2..-1 and count..count+1. A single reliable sample mirrors flat onto
/// the free edge so the curvature system stays positive definite.
fn anchors(
    pcm: &[f64],
    stride: usize,
    start: usize,
    end: usize,
    count: usize,
    sign: f64,
) -> Vec<(isize, f64)> {
    let mut anchors = Vec::new();
    if let Some(i) = start.checked_sub(stride) {
        anchors.push((-1, pcm[i] * sign));
        if let Some(j) = i.checked_sub(stride) {
            anchors.push((-2, pcm[j] * sign));
        }
    }
    if end < pcm.len() {
        anchors.push((count as isize, pcm[end] * sign));
        if let Some(v) = pcm.get(end + stride) {
            anchors.push((count as isize + 1, v * sign));
        }
    }
    if anchors.len() == 1 {
        let (p, v) = anchors[0];
        anchors.push((if p < 0 { count as isize } else { -1 }, v));
    }
    anchors
}

/// The discrete minimum-curvature (smoothing spline) reconstruction of one
/// clipped run. `anchors` are (node position, fixed value) pairs; `fixed`
/// additionally pins individual run samples during the measurement-model
/// iterations. The normal equations of the summed squared second differences
/// form a pentadiagonal system solved by a banded LDL^T factorization with a
/// small ridge for conditioning. This is the deterministic analogue of the
/// self-supervised reconstruction from clipped measurements: the smoothness
/// prior and the measurement model, without trained parameters.
fn minimum_curvature(
    count: usize,
    anchors: &[(isize, f64)],
    fixed: &[Option<f64>],
    out: &mut [f64],
) {
    // Banded storage of the symmetric Hessian H = A^T A (bandwidth 2):
    // h0[i] = H[i][i], h1[i] = H[i][i+1], h2[i] = H[i][i+2]; rhs is the load.
    let mut h0 = vec![0.0; count];
    let mut h1 = vec![0.0; count.saturating_sub(1)];
    let mut h2 = vec![0.0; count.saturating_sub(2)];
    let mut rhs = vec![0.0; count];
    let p_min = anchors.iter().map(|(p, _)| *p).min().unwrap_or(0).min(0);
    let p_max = anchors
        .iter()
        .map(|(p, _)| *p)
        .max()
        .unwrap_or(count as isize - 1)
        .max(count as isize - 1);
    for q in p_min..=p_max - 2 {
        let mut cst = 0.0;
        let mut terms: [(usize, f64); 3] = [(usize::MAX, 0.0); 3];
        let mut n = 0;
        for (offset, coeff) in [(0isize, 1.0), (1, -2.0), (2, 1.0)] {
            let p = q + offset;
            if p < 0 || p >= count as isize {
                if let Some(&(_, v)) = anchors.iter().find(|(k, _)| *k == p) {
                    cst += coeff * v;
                }
            } else if let Some(v) = fixed[p as usize] {
                cst += coeff * v;
            } else {
                terms[n] = (p as usize, coeff);
                n += 1;
            }
        }
        let terms = &terms[..n];
        for &(k1, c1) in terms {
            rhs[k1] -= c1 * cst;
            for &(k2, c2) in terms {
                // Each unordered pair contributes its outer product once;
                // the reversed order would double every off-diagonal band.
                if k2 < k1 {
                    continue;
                }
                let entry = c1 * c2;
                match k2 - k1 {
                    0 => h0[k1] += entry,
                    1 => h1[k1] += entry,
                    2 => h2[k1] += entry,
                    _ => unreachable!("second differences couple columns at most two apart"),
                }
            }
        }
    }
    for slot in h0.iter_mut() {
        *slot += 1e-9;
    }
    // Pin each measurement-model sample: its row becomes the identity and its
    // band coupling moves to the right-hand side of the free neighbours.
    for k in 0..count {
        let Some(v) = fixed[k] else { continue };
        if k >= 1 {
            let c = h1[k - 1];
            if fixed[k - 1].is_none() {
                rhs[k - 1] -= c * v;
            }
            h1[k - 1] = 0.0;
        }
        if k >= 2 {
            let c = h2[k - 2];
            if fixed[k - 2].is_none() {
                rhs[k - 2] -= c * v;
            }
            h2[k - 2] = 0.0;
        }
        if k + 1 < count {
            let c = h1[k];
            if fixed[k + 1].is_none() {
                rhs[k + 1] -= c * v;
            }
            h1[k] = 0.0;
        }
        if k + 2 < count {
            let c = h2[k];
            if fixed[k + 2].is_none() {
                rhs[k + 2] -= c * v;
            }
            h2[k] = 0.0;
        }
        h0[k] = 1.0;
        rhs[k] = v;
    }
    // Banded LDL^T factorization: H = L D L^T with unit-diagonal L of
    // bandwidth 2. The ridge keeps every pivot positive.
    let mut d = vec![0.0; count];
    let mut l1 = vec![0.0; count.saturating_sub(1)];
    let mut l2 = vec![0.0; count.saturating_sub(2)];
    for i in 0..count {
        let mut dii = h0[i];
        if i >= 1 {
            dii -= l1[i - 1] * l1[i - 1] * d[i - 1];
        }
        if i >= 2 {
            dii -= l2[i - 2] * l2[i - 2] * d[i - 2];
        }
        d[i] = if dii > 0.0 { dii } else { 1e-12 };
        if i + 1 < count {
            let mut num = h1[i];
            if i >= 1 {
                num -= l2[i - 1] * d[i - 1] * l1[i - 1];
            }
            l1[i] = num / d[i];
        }
        if i + 2 < count {
            l2[i] = h2[i] / d[i];
        }
    }
    // Forward substitution L y = rhs, in place.
    for i in 1..count {
        rhs[i] -= l1[i - 1] * rhs[i - 1];
        if i >= 2 {
            rhs[i] -= l2[i - 2] * rhs[i - 2];
        }
    }
    for i in 0..count {
        rhs[i] /= d[i];
    }
    // Back substitution L^T x = z, in place. The reverse walk consumes the
    // already-solved neighbours in `out`, so the pinned identity rows are
    // reproduced exactly and the active-set argument below holds.
    for i in (0..count).rev() {
        let mut x = rhs[i];
        if i + 1 < count {
            x -= l1[i] * out[i + 1];
        }
        if i + 2 < count {
            x -= l2[i] * out[i + 2];
        }
        out[i] = x;
    }
}

/// Refine the minimum-curvature spline of one run against the clipping
/// measurement model: a truly clipped sample lies at or above the observed
/// plateau and at or below the documented lift bound. Violators are pinned and
/// the curvature system re-solved until the run is consistent. Every pass pins
/// each violating sample, and a pinned sample's identity row reproduces it
/// exactly in every later solve, so the active set grows monotonically: the
/// loop performs at most one solve per sample and returns as soon as a solve
/// leaves every sample inside the measurement box. It returns the number of
/// active-set solves it performed. Cancellation is checked before every solve.
fn spline_refine(
    anchors: &[(isize, f64)],
    count: usize,
    peak: f64,
    bound: f64,
    curve: &mut [f64],
    stop: &AtomicBool,
) -> Result<usize> {
    let mut fixed: Vec<Option<f64>> = vec![None; count];
    let ceiling = peak + bound;
    let mut passes = 0;
    loop {
        check(stop)?;
        passes += 1;
        minimum_curvature(count, anchors, &fixed, curve);
        let mut delta = 0.0f64;
        let mut changed = false;
        for (j, value) in curve.iter_mut().enumerate() {
            if j % 4096 == 0 {
                check(stop)?;
            }
            let clamped = value.clamp(peak, ceiling);
            if clamped != *value {
                delta = delta.max((clamped - *value).abs());
                fixed[j] = Some(clamped);
                *value = clamped;
                changed = true;
            }
        }
        if !changed || delta < 1e-12 {
            return Ok(passes);
        }
    }
}

impl Signal<'_> {
    // Coordinates are frame numbers. Reflect a missing shoulder at a file
    // boundary so the one-sided continuation has zero slope at the edge.
    fn interpolate(&self, start: usize, end: usize, rail: f64, part: &mut Part) -> Result<()> {
        let count = (end - start) / self.channels;
        if count < self.settings.min_run {
            return Ok(());
        }
        let sign = rail.signum();
        let peak = rail.abs();
        if sign > 0.0 {
            part.stats.positive_runs += 1;
        } else {
            part.stats.negative_runs += 1;
        }
        part.stats.clipped_samples += count;
        let stride = self.channels;
        let shoulder = |at: usize, prev: Option<usize>| {
            let height = self.pcm[at] * sign;
            // Estimate the inward derivative from the reliable side. A
            // falling or absent tangent cannot bridge the observed step.
            let step = peak - height;
            let slope = prev
                .and_then(|i| self.pcm.get(i))
                .map_or(step, |v| height - v * sign);
            (height, slope.max(step))
        };
        let left = start
            .checked_sub(stride)
            .map(|i| shoulder(i, i.checked_sub(stride)));
        let right = (end < self.pcm.len()).then(|| shoulder(end, end.checked_add(stride)));
        let (a, b, span, offset) = match (left, right) {
            (Some(a), Some(b)) => (a, b, count + 1, 0),
            (Some(a), None) => (a, a, 2 * count + 1, 0),
            (None, Some(b)) => (b, b, 2 * count + 1, count),
            (None, None) => {
                // A channel saturated from beginning to end has no evidence
                // from which to infer a waveform.
                part.stats.unresolved_runs += 1;
                return Ok(());
            }
        };

        let span = span as f64;
        let bound = peak * self.lift;
        let before = part.changes.len();
        part.changes.try_reserve(count).map_err(|e| e.to_string())?;

        // The reconstruction curve. The cubic Hermite bridge is the baseline;
        // when its parabolic lower envelope dominates the run, the curve is
        // replaced by the minimum-curvature spline through the real shoulder
        // samples and refined against the clipping measurement model.
        if part.curve.len() < count {
            part.curve.resize(count, 0.0);
        }
        let curve = &mut part.curve[..count];
        kernels::curve_hermite(curve, offset, span, a.0, a.1, b.0, b.1, self.isa);
        let dominance = curve.iter().filter(|value| **value < peak).count();
        if dominance * 2 > count {
            let anchors = anchors(self.pcm, stride, start, end, count, sign);
            spline_refine(&anchors, count, peak, bound, curve, self.stop)?;
        }
        if part.values.len() < count {
            part.values.resize(count, 0.0);
        }
        let values = &mut part.values[..count];
        kernels::excess_map(values, curve, offset, span, peak, a.0, b.0, bound, self.isa);

        for (j, i) in (start..end).step_by(stride).enumerate() {
            if j % 4096 == 0 {
                check(self.stop)?;
            }
            let value = values[j];
            if !value.is_finite() {
                return Err("Peak interpolation exceeded the sample range".into());
            }
            if value > self.pcm[i].abs() {
                part.stats.reconstructed_peak = part.stats.reconstructed_peak.max(value);
                part.changes.push((i, sign * value));
            }
        }
        if part.changes.len() == before {
            part.stats.unresolved_runs += 1;
        }
        Ok(())
    }

    fn scan(&self, range: std::ops::Range<usize>) -> Result<Part> {
        let mut part = Part::default();
        let step = self.channels;
        part.stats.input_peak =
            part.stats
                .input_peak
                .max(kernels::max_abs(self.pcm, range.start, range.end, self.isa));
        for (n, i) in range.enumerate() {
            if n % 4096 == 0 {
                check(self.stop)?;
            }
            let x = self.pcm[i];
            if !x.is_finite() {
                return Err("Audio contains non-finite samples".into());
            }
            let threshold = if x < 0.0 {
                self.settings.negative_threshold
            } else {
                self.settings.threshold
            };
            let sign = x.signum();
            // The worker holding the first sample owns the entire same-sign
            // excursion, including any part beyond its partition boundary.
            if x.abs() < threshold || (i >= step && self.pcm[i - step] * sign >= threshold) {
                continue;
            }
            let mut end = i;
            let mut peak = x.abs();
            while end < self.pcm.len() && self.pcm[end] * sign >= threshold {
                if (end - i) / step % 4096 == 0 {
                    check(self.stop)?;
                }
                peak = peak.max(self.pcm[end].abs());
                end += step;
            }
            let limit = threshold + (peak - threshold) * (1.0 - self.settings.sensitivity);
            let mut first = None;
            for (j, at) in (i..end).step_by(step).enumerate() {
                if j % 4096 == 0 {
                    check(self.stop)?;
                }
                if self.pcm[at].abs() >= limit.min(peak) {
                    first.get_or_insert(at);
                } else if let Some(start) = first.take() {
                    self.interpolate(start, at, sign * peak, &mut part)?;
                }
            }
            if let Some(start) = first {
                self.interpolate(start, end, sign * peak, &mut part)?;
            }
        }
        Ok(part)
    }
}

/// Repair one track, retaining channel balance with a single peak-derived
/// attenuation. A clean track stays bit exact, even with headroom requested.
/// Zero workers selects all available logical processors. The input is a
/// private working buffer and must be discarded on cancellation or error.
pub fn repair(
    samples: &mut [f64],
    channels: usize,
    settings: Settings,
    workers: usize,
    stop: &AtomicBool,
) -> Result<Statistics> {
    settings.validate()?;
    check(stop)?;
    if channels == 0 || samples.is_empty() || samples.len() % channels != 0 {
        return Err("Expected nonempty complete audio frames".into());
    }
    let active = if workers == 0 {
        crate::memory_budget::host_cpu_cores()
    } else {
        workers
    };
    let isa = kernels::Isa::detect();
    let signal = Signal {
        pcm: samples,
        channels,
        settings,
        lift: 10f64.powf(settings.max_lift_db / 20.0) - 1.0,
        stop,
        isa,
    };
    let len = signal.pcm.len();
    let boundary = |i: usize| i * (len / active) + i.min(len % active);
    let parts: Vec<Part> = if let Some(schedule) = ConversionSchedule::current() {
        // R4: dispatch the partitions through the shared bounded scheduler's
        // ordered path instead of spawning a second worker pool inside the
        // operation, so concurrent operations share one bounded pool.
        let mut ranges: Vec<std::ops::Range<usize>> = Vec::new();
        ranges
            .try_reserve_exact(active)
            .map_err(|e| e.to_string())?;
        for i in 0..active {
            check(stop)?;
            ranges.push(boundary(i)..boundary(i + 1));
        }
        let results = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            schedule.ordered(active, |i| signal.scan(ranges[i].clone()))
        }))
        .map_err(|_| "Audio worker interrupted")?;
        let mut parts = Vec::with_capacity(results.len());
        for result in results {
            parts.push(result?);
        }
        parts
    } else {
        thread::scope(|scope| -> Result<Vec<Part>> {
            let mut tasks = Vec::new();
            tasks
                .try_reserve_exact(active - 1)
                .map_err(|e| e.to_string())?;
            let mut parts = Vec::new();
            parts.try_reserve_exact(active).map_err(|e| e.to_string())?;
            let signal = &signal;
            for i in 1..active {
                check(stop)?;
                let range = boundary(i)..boundary(i + 1);
                tasks.push(
                    thread::Builder::new()
                        .spawn_scoped(scope, move || signal.scan(range))
                        .map_err(|e| format!("Cannot start audio worker: {e}"))?,
                );
            }
            parts.push(signal.scan(0..boundary(1))?);
            for task in tasks {
                parts.push(task.join().map_err(|_| "Audio worker interrupted")??);
            }
            Ok(parts)
        })?
    };
    let mut total = Statistics {
        gain: 1.0,
        workers_used: active,
        ..Statistics::default()
    };
    for Part { stats, changes, .. } in parts {
        total.positive_runs += stats.positive_runs;
        total.negative_runs += stats.negative_runs;
        total.clipped_samples += stats.clipped_samples;
        total.unresolved_runs += stats.unresolved_runs;
        total.repaired_samples += changes.len();
        total.input_peak = total.input_peak.max(stats.input_peak);
        total.reconstructed_peak = total.reconstructed_peak.max(stats.reconstructed_peak);
        for (j, (i, value)) in changes.into_iter().enumerate() {
            if j % 4096 == 0 {
                check(stop)?;
            }
            samples[i] = value;
        }
    }
    total.reconstructed_peak = total.reconstructed_peak.max(total.input_peak);
    if total.repaired_samples > 0 {
        total.gain = (10f64.powf(-settings.headroom_db / 20.0) / total.reconstructed_peak).min(1.0);
        if total.gain <= 0.0 {
            return Err("Headroom exceeds the available numeric range".into());
        }
        if total.gain < 1.0 {
            for block in samples.chunks_mut(4096) {
                check(stop)?;
                kernels::apply_gain(block, total.gain, isa);
            }
        }
    }
    check(stop)?;
    Ok(total)
}

#[cfg(test)]
mod tests {
    use super::*;

    static RUN: AtomicBool = AtomicBool::new(false);

    #[test]
    fn audio_declipping_improves_clipped_tone_and_preserves_clean_samples_and_balance() {
        let clean: Vec<f64> = (0..4800)
            .map(|i| 1.25 * (i as f64 * std::f64::consts::TAU / 48.0).sin())
            .collect();
        let mut pcm: Vec<_> = clean
            .iter()
            .flat_map(|x| [x.clamp(-1., 1.), 0.17])
            .collect();
        let stats = repair(&mut pcm, 2, Settings::default(), 4, &RUN).unwrap();
        assert_eq!((stats.positive_runs, stats.negative_runs), (100, 100));
        assert_eq!(stats.clipped_samples, stats.repaired_samples);
        assert!(stats.reconstructed_peak > 1.2);
        let peak = pcm.iter().map(|x| x.abs()).fold(0., f64::max);
        assert!((20. * peak.log10() + 1.).abs() < 1e-10);
        let (mut baseline, mut error) = (0., 0.);
        for (pair, &x) in pcm.chunks_exact(2).zip(&clean) {
            assert_eq!(pair[1], 0.17 * stats.gain);
            if x.abs() < 1.0 {
                assert_eq!(pair[0], x * stats.gain);
            }
            baseline += (x.clamp(-1., 1.) - x).powi(2);
            error += (pair[0] / stats.gain - x).powi(2);
        }
        assert!(error < baseline / 10.0, "{error} vs {baseline}");
    }

    #[test]
    fn audio_declipping_threshold_sensitivity_polarity_and_minimum_are_independent() {
        let source = [0., 0.4, 0.8, 0.79, 0.8, 0.41, 0., -0.7, -0.7, 0.];
        let mut pcm = source;
        let mut s = Settings {
            threshold: 0.75,
            ..Settings::default()
        };
        assert_eq!(repair(&mut pcm, 1, s, 2, &RUN).unwrap().clipped_samples, 0);
        assert!(pcm == source);
        s.sensitivity = 0.5;
        assert_eq!(repair(&mut pcm, 1, s, 2, &RUN).unwrap().clipped_samples, 3);
        assert!(pcm[3] > pcm[2]);
        s.negative_threshold = 0.7;
        s.sensitivity = 0.;
        assert_eq!(
            repair(&mut source.clone(), 1, s, 3, &RUN)
                .unwrap()
                .negative_runs,
            1
        );
        s.min_run = 1;
        assert_eq!(
            repair(&mut source.clone(), 1, s, 1, &RUN)
                .unwrap()
                .positive_runs,
            2
        );
    }

    #[test]
    fn audio_declipping_partitions_single_channel_runs_and_handles_edges() {
        let mut mono = vec![1.; 52];
        mono.extend([0.4, 0., -0.4, -1., -1., 1., 1., 0.1]);
        mono.extend([-1.; 91]);
        let mut many = mono.clone();
        let one = repair(&mut mono, 1, Settings::default(), 1, &RUN).unwrap();
        let parallel = repair(&mut many, 1, Settings::default(), 13, &RUN).unwrap();
        assert_eq!(parallel.workers_used, 13);
        assert_eq!(many, mono);
        assert_eq!((one.positive_runs, one.negative_runs), (2, 2));
        assert_eq!(parallel.clipped_samples, 147);
        assert!(mono[0] > mono[50] && mono[150] < mono[60]);
        let mut constant = [1.; 10];
        let stats = repair(&mut constant, 1, Settings::default(), 2, &RUN).unwrap();
        assert_eq!((stats.unresolved_runs, stats.repaired_samples), (1, 0));
        assert_eq!(constant, [1.; 10]);
    }

    #[test]
    fn audio_declipping_explicit_workers_are_independent_of_clip_length() {
        let mut short = [0., 1., 1., 0.];
        let stats = repair(&mut short, 1, Settings::default(), 7, &RUN).unwrap();
        assert_eq!(stats.workers_used, 7);
        assert_eq!(stats.repaired_samples, 2);
        assert!(repair(&mut short, 1, Settings::default(), usize::MAX, &RUN).is_err());
    }

    #[test]
    fn audio_declipping_rejects_invalid_signal_configuration_and_cancellation() {
        let s = Settings::default();
        assert!(repair(&mut [0.], 2, s, 1, &RUN).is_err());
        assert!(repair(&mut [f64::NAN], 1, s, 1, &RUN).is_err());
        assert!(repair(&mut [0.], 1, s, 1, &AtomicBool::new(true)).is_err());
        for bad in [
            Settings {
                sensitivity: 1.2,
                ..s
            },
            Settings { min_run: 0, ..s },
            Settings { threshold: 0., ..s },
            Settings {
                negative_threshold: -1.,
                ..s
            },
            Settings {
                headroom_db: -2.,
                ..s
            },
            Settings {
                max_lift_db: f64::INFINITY,
                ..s
            },
        ] {
            assert!(bad.validate().is_err());
        }
    }

    #[test]
    fn audio_declipping_dispatches_through_the_shared_bounded_scheduler() {
        let clean: Vec<f64> = (0..4800)
            .map(|i| 1.25 * (i as f64 * std::f64::consts::TAU / 48.0).sin())
            .collect();
        let mut pcm: Vec<_> = clean
            .iter()
            .flat_map(|x| [x.clamp(-1., 1.), 0.17])
            .collect();
        let mut direct = pcm.clone();
        let expected = repair(&mut direct, 2, Settings::default(), 4, &RUN).unwrap();
        let schedule = ConversionSchedule::new(4, 64 << 10);
        let scheduled = schedule.run(|| repair(&mut pcm, 2, Settings::default(), 4, &RUN).unwrap());
        assert_eq!(scheduled, expected);
        assert_eq!(pcm, direct);
        assert!(
            schedule.observed_workers() > 1,
            "the repair did not dispatch through the scheduler pool"
        );
    }

    #[test]
    fn audio_declipping_kernels_agree_with_the_scalar_baseline() {
        let curve: Vec<f64> = (0..1000)
            .map(|j| 0.4 + 0.6 * (j as f64 / 300.).sin())
            .collect();
        for isa in [
            kernels::Isa::Scalar,
            kernels::Isa::Sse2,
            kernels::Isa::Avx2Fma,
            kernels::Isa::Avx512F,
            kernels::Isa::Neon,
        ] {
            let mut vector_curve = vec![0.0; curve.len()];
            kernels::curve_hermite(&mut vector_curve, 3, 251.0, 0.42, 0.11, 0.39, -0.07, isa);
            let mut scalar_curve = vec![0.0; curve.len()];
            kernels::curve_hermite(
                &mut scalar_curve,
                3,
                251.0,
                0.42,
                0.11,
                0.39,
                -0.07,
                kernels::Isa::Scalar,
            );
            for (v, s) in vector_curve.iter().zip(&scalar_curve) {
                assert!((v - s).abs() < 1e-9, "curve_hermite {isa:?}: {v} vs {s}");
            }
            let mut vector_map = vec![0.0; curve.len()];
            let mut scalar_map = vec![0.0; curve.len()];
            kernels::excess_map(&mut vector_map, &curve, 3, 251.0, 0.5, 0.42, 0.39, 1.4, isa);
            kernels::excess_map(
                &mut scalar_map,
                &curve,
                3,
                251.0,
                0.5,
                0.42,
                0.39,
                1.4,
                kernels::Isa::Scalar,
            );
            for (v, s) in vector_map.iter().zip(&scalar_map) {
                assert!((v - s).abs() < 1e-9, "excess_map {isa:?}: {v} vs {s}");
            }
            let mut samples: Vec<f64> = (0..1000).map(|j| j as f64 * 1e-3).collect();
            let mut expected = samples.clone();
            for s in expected.iter_mut() {
                *s *= 0.25;
            }
            kernels::apply_gain(&mut samples, 0.25, isa);
            for (v, s) in samples.iter().zip(&expected) {
                assert!((v - s).abs() < 1e-12, "apply_gain {isa:?}: {v} vs {s}");
            }
            let scalar_max = kernels::max_abs(&curve, 0, curve.len(), kernels::Isa::Scalar);
            let vector_max = kernels::max_abs(&curve, 0, curve.len(), isa);
            assert!(
                (vector_max - scalar_max).abs() < 1e-9,
                "max_abs {isa:?}: {vector_max} vs {scalar_max}"
            );
        }
    }

    #[test]
    fn audio_declipping_curvature_reconstruction_meets_the_hermite_baseline() {
        // A fast-attack, slow-decay waveform clipped hard: the cubic bridge's
        // parabolic envelope and clamped tangents misrepresent the asymmetric
        // shoulders, while the curvature spline tracks the real samples.
        let threshold = 0.5;
        let period = 240usize;
        let clean: Vec<f64> = (0..period * 16)
            .map(|i| {
                let phase = i % period;
                if phase < period / 3 {
                    -0.9 + 1.8 * phase as f64 / (period / 3) as f64
                } else {
                    0.9 - 1.8 * (phase - period / 3) as f64 / (period - period / 3) as f64
                }
            })
            .collect();
        let clipped: Vec<f64> = clean
            .iter()
            .map(|x| x.clamp(-threshold, threshold))
            .collect();
        let settings = Settings {
            threshold,
            negative_threshold: threshold,
            sensitivity: 0.5,
            min_run: 2,
            max_lift_db: 8.0,
            headroom_db: 0.0,
        };
        let mut repaired = clipped.clone();
        let stats = repair(&mut repaired, 1, settings, 4, &RUN).unwrap();
        let baseline = hermite_baseline(&clipped, threshold, 0.5, 8.0, 2);
        let error =
            |out: &[f64]| -> f64 { out.iter().zip(&clean).map(|(x, y)| (x - y).powi(2)).sum() };
        let produced: f64 = repaired
            .iter()
            .zip(&clean)
            .map(|(x, y)| (x / stats.gain - y).powi(2))
            .sum();
        assert!(stats.repaired_samples > 0);
        // The measurement model: the reconstruction stays inside the
        // documented lift bound above the observed plateau.
        let lift = 10f64.powf(8.0 / 20.0);
        assert!(stats.reconstructed_peak <= threshold * lift + 1e-9);
        assert!(
            produced <= error(&baseline) + 1e-9,
            "curvature reconstruction {produced} did not meet Hermite baseline {:?}",
            error(&baseline)
        );
    }

    #[test]
    fn audio_declipping_curvature_reconstruction_refines_long_damaged_runs() {
        // A slow tone clipped just below its peak: the Hermite bridge's lower
        // envelope dominates, so the curvature spline with the measurement-model
        // refinement takes over and every repaired sample stays in the box.
        let threshold = 0.99;
        let clean: Vec<f64> = (0..20000)
            .map(|i| 1.05 * (i as f64 * std::f64::consts::TAU / 4000.0).sin())
            .collect();
        let clipped: Vec<f64> = clean
            .iter()
            .map(|x| x.clamp(-threshold, threshold))
            .collect();
        let mut repaired = clipped.clone();
        let settings = Settings {
            threshold,
            negative_threshold: threshold,
            sensitivity: 0.0,
            min_run: 2,
            max_lift_db: 12.0,
            headroom_db: 0.0,
        };
        let stats = repair(&mut repaired, 1, settings, 4, &RUN).unwrap();
        assert!(stats.repaired_samples > 0);
        let lift = 10f64.powf(12.0 / 20.0);
        for (x, y) in repaired.iter().zip(&clipped) {
            // Every delivered sample is either an untouched original or a
            // reconstruction inside the observed plateau and the lift bound.
            assert!(x.abs() <= threshold * lift + 1e-9 || x == y);
        }
        assert!(stats.reconstructed_peak <= threshold * lift + 1e-9);
    }

    /// The shipped cubic-Hermite reconstruction reproduced verbatim as the
    /// comparative baseline. Mono only; the detection matches the production
    /// scan for a single-channel signal.
    fn hermite_baseline(
        pcm: &[f64],
        threshold: f64,
        sensitivity: f64,
        max_lift_db: f64,
        min_run: usize,
    ) -> Vec<f64> {
        let lift = 10f64.powf(max_lift_db / 20.0) - 1.0;
        let mut out = pcm.to_vec();
        let mut i = 0;
        while i < pcm.len() {
            let x = pcm[i];
            if x.abs() < threshold {
                i += 1;
                continue;
            }
            let sign = x.signum();
            let mut end = i;
            let mut peak = x.abs();
            while end < pcm.len() && pcm[end] * sign >= threshold {
                peak = peak.max(pcm[end].abs());
                end += 1;
            }
            if (end - i) >= min_run {
                let limit = threshold + (peak - threshold) * (1.0 - sensitivity);
                let mut first = None;
                for (j, at) in (i..end).enumerate() {
                    if pcm[at].abs() >= limit.min(peak) {
                        first.get_or_insert(at);
                    } else if let Some(start) = first.take() {
                        bridge(&mut out, pcm, start, at, sign * peak, lift);
                    }
                }
                if let Some(start) = first {
                    bridge(&mut out, pcm, start, end, sign * peak, lift);
                }
            }
            i = end;
        }
        out
    }

    /// The cubic Hermite bridge, parabolic lower envelope, and soft saturation
    /// of the shipped implementation for one mono run.
    fn bridge(out: &mut [f64], pcm: &[f64], start: usize, end: usize, rail: f64, lift: f64) {
        let count = end - start;
        let sign = rail.signum();
        let peak = rail.abs();
        let shoulder = |at: usize, prev: Option<usize>| {
            let height = pcm[at] * sign;
            let step = peak - height;
            let slope = prev
                .and_then(|i| pcm.get(i))
                .map_or(step, |v| height - v * sign);
            (height, slope.max(step))
        };
        let left = start.checked_sub(1).map(|i| shoulder(i, i.checked_sub(1)));
        let right = (end < pcm.len()).then(|| shoulder(end, end.checked_add(1)));
        let (a, b, span, offset) = match (left, right) {
            (Some(a), Some(b)) => (a, b, count + 1, 0),
            (Some(a), None) => (a, a, 2 * count + 1, 0),
            (None, Some(b)) => (b, b, 2 * count + 1, count),
            (None, None) => return,
        };
        let span = span as f64;
        let bound = peak * lift;
        for (j, i) in (start..end).enumerate() {
            let t = (offset + j + 1) as f64 / span;
            let u = 1.0 - t;
            let curve = u * u * ((1.0 + 2.0 * t) * a.0 + t * span * a.1)
                + t * t * ((1.0 + 2.0 * u) * b.0 + u * span * b.1);
            let floor = t * u * ((peak - a.0) * u + (peak - b.0) * t) / span;
            let excess = (curve - peak).max(floor);
            let value = peak + excess / 1.0f64.hypot(excess / bound);
            if value.is_finite() && value > pcm[i].abs() {
                out[i] = sign * value;
            }
        }
    }

    /// The refinement loop carries no fixed ceiling: it returns only when a
    /// solve leaves every sample inside the measurement box. A long run whose
    /// reliable shoulders sit below the observed plateau forces the first
    /// solve to violate, so refinement must iterate past it and still land
    /// consistent inside the box.
    #[test]
    fn audio_declipping_refinement_continues_until_consistent() {
        let count = 4000usize;
        let anchors = vec![
            (-2, 0.2),
            (-1, 0.3),
            (count as isize, 0.3),
            (count as isize + 1, 0.2),
        ];
        let peak = 1.0;
        let bound = peak * (10f64.powf(12.0 / 20.0) - 1.0);
        let ceiling = peak + bound;
        let stop = AtomicBool::new(false);
        let mut curve = vec![0.0; count];
        let passes = spline_refine(&anchors, count, peak, bound, &mut curve, &stop).unwrap();
        assert!(passes >= 2, "refinement stopped after {passes} solve(s)");
        for (j, value) in curve.iter().enumerate() {
            assert!(
                *value >= peak - 1e-9 && *value <= ceiling + 1e-9,
                "sample {j} = {value} outside [{peak}, {ceiling}]"
            );
        }
    }

    /// Cancellation is checked before every active-set solve, so a stopped
    /// request fails fast instead of running the reconstruction to completion.
    #[test]
    fn audio_declipping_refinement_is_cancellable() {
        let count = 4000usize;
        let anchors = vec![
            (-2, 0.2),
            (-1, 0.3),
            (count as isize, 0.3),
            (count as isize + 1, 0.2),
        ];
        let peak = 1.0;
        let bound = peak * (10f64.powf(12.0 / 20.0) - 1.0);
        let stop = AtomicBool::new(true);
        let mut curve = vec![0.0; count];
        let err = spline_refine(&anchors, count, peak, bound, &mut curve, &stop).unwrap_err();
        assert_eq!(err, "Audio declipping cancelled");
    }

    /// The active-set termination argument requires a pinned sample's identity
    /// row to be reproduced exactly by every later solve. Pinning zeroes the
    /// couplings around the row, which forces the LDL^T multipliers that touch
    /// it to zero, so the exact back substitution L^T x = z returns the pinned
    /// value unchanged and the active set grows monotonically.
    #[test]
    fn audio_declipping_pinned_samples_are_reproduced_exactly() {
        let count = 8usize;
        let anchors = vec![(-2, 0.9), (-1, 0.95), (8, 0.95), (9, 0.9)];
        let mut fixed: Vec<Option<f64>> = vec![None; count];
        fixed[2] = Some(1.0);
        fixed[5] = Some(1.0);
        let mut out = vec![0.0; count];
        minimum_curvature(count, &anchors, &fixed, &mut out);
        assert_eq!(out[2], 1.0);
        assert_eq!(out[5], 1.0);
    }

    /// Assembly regression for the curvature Hessian: every second-difference
    /// window must contribute its outer product to the symmetric bands once.
    /// Counting each off-diagonal pair twice makes the quadratic form
    /// indefinite, and the banded solve collapses onto clamped pivots whose
    /// multipliers overflow into NaN. With anchors (-2, 1), (-1, 0), (2, 0)
    /// and (3, 0) the single free pair obeys [[6, -4], [-4, 6]] x = [-1, 0],
    /// whose exact solution is [-0.3, -0.2].
    #[test]
    fn audio_declipping_curvature_system_is_the_true_normal_equations() {
        let count = 2usize;
        let anchors = vec![(-2, 1.0), (-1, 0.0), (2, 0.0), (3, 0.0)];
        let fixed: Vec<Option<f64>> = vec![None; count];
        let mut out = vec![0.0; count];
        minimum_curvature(count, &anchors, &fixed, &mut out);
        assert!((out[0] + 0.3).abs() < 1e-6, "out[0] = {}", out[0]);
        assert!((out[1] + 0.2).abs() < 1e-6, "out[1] = {}", out[1]);
    }

    /// The in-house measurement behind the documented numeric defaults:
    /// threshold 0.99, min_run 2, max_lift_db 12 and headroom_db 1. Every
    /// assertion is a measurement on synthetic material with the shipped
    /// defaults, and docs/audio-declipping.md cites this test as the source
    /// of its default values.
    #[test]
    fn audio_declipping_documented_defaults_measure_as_intended() {
        let defaults = Settings::default();
        assert_eq!(
            (
                defaults.threshold,
                defaults.min_run,
                defaults.max_lift_db,
                defaults.headroom_db
            ),
            (0.99, 2, 12.0, 1.0)
        );
        let period = 4000usize;
        let clean: Vec<f64> = (0..period * 5)
            .map(|i| 1.05 * (i as f64 * std::f64::consts::TAU / period as f64).sin())
            .collect();
        let clipped: Vec<f64> = clean.iter().map(|x| x.clamp(-0.99, 0.99)).collect();

        // threshold 0.99: a hard-clipped tone is detected as exactly its
        // above-threshold samples, in exactly one run per polarity per period.
        let truth = clipped.iter().filter(|x| x.abs() >= 0.99).count();
        let mut material = clipped.clone();
        let stats = repair(&mut material, 1, defaults, 2, &RUN).unwrap();
        assert_eq!((stats.positive_runs, stats.negative_runs), (5, 5));
        assert_eq!(stats.clipped_samples, truth);

        // max_lift_db 12 and headroom_db 1: the reconstruction stays inside
        // the documented lift box, and delivery holds the peak one decibel
        // below full scale whenever reconstruction exceeds it.
        let lift = 10f64.powf(12.0 / 20.0);
        assert!(stats.reconstructed_peak <= 0.99 * lift + 1e-9);
        assert!(stats.gain < 1.0);
        assert!((stats.gain - 10f64.powf(-1.0 / 20.0) / stats.reconstructed_peak).abs() < 1e-12);
        let delivered_peak = material.iter().map(|x| x.abs()).fold(0., f64::max);
        assert!((20. * delivered_peak.log10() + 1.0).abs() < 1e-9);

        // The default reconstruction meets the shipped cubic-Hermite baseline
        // on the same material.
        let baseline = hermite_baseline(&clipped, 0.99, 0.0, 12.0, 2);
        let error =
            |out: &[f64]| -> f64 { out.iter().zip(&clean).map(|(x, y)| (x - y).powi(2)).sum() };
        let produced: f64 = material
            .iter()
            .zip(&clean)
            .map(|(x, y)| (x / stats.gain - y).powi(2))
            .sum();
        assert!(
            produced <= error(&baseline) + 1e-9,
            "defaults produced {produced} vs Hermite baseline {:?}",
            error(&baseline)
        );

        // Unclipped material peaking below the default threshold produces no
        // runs at all.
        let quiet: Vec<f64> = (0..period)
            .map(|i| 0.98 * (i as f64 * std::f64::consts::TAU / period as f64).sin())
            .collect();
        let mut untouched = quiet.clone();
        let quiet_stats = repair(&mut untouched, 1, defaults, 2, &RUN).unwrap();
        assert_eq!(
            (quiet_stats.positive_runs, quiet_stats.negative_runs),
            (0, 0)
        );
        assert_eq!(quiet_stats.repaired_samples, 0);
        assert!(untouched == quiet);

        // min_run 2: isolated single-sample exceedances (unclipped transients)
        // are excluded, while the same spikes are included at min_run 1 and
        // true plateau runs above are unaffected by the difference.
        let mut spiky = vec![0.0; period];
        for at in [500usize, 1500, 2500, 3500] {
            spiky[at] = 1.0;
        }
        let mut excluded = spiky.clone();
        let excluded_stats = repair(&mut excluded, 1, defaults, 2, &RUN).unwrap();
        assert_eq!(excluded_stats.clipped_samples, 0);
        assert_eq!(excluded_stats.repaired_samples, 0);
        let mut included = spiky.clone();
        let lone = Settings {
            min_run: 1,
            ..defaults
        };
        let included_stats = repair(&mut included, 1, lone, 2, &RUN).unwrap();
        assert_eq!(included_stats.clipped_samples, 4);
        assert_eq!(included_stats.repaired_samples, 4);
    }
}
