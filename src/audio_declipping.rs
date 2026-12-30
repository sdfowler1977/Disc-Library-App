//! Signed clipping detection and constrained interpolation of interleaved PCM.
//! The two shoulders of a peak always come from the original channel. See
//! docs/audio-declipping.md for the detection model and research references.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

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
        for (j, i) in (start..end).step_by(stride).enumerate() {
            if j % 4096 == 0 {
                check(self.stop)?;
            }
            let t = (offset + j + 1) as f64 / span;
            let u = 1.0 - t;
            // Cubic Hermite basis with both tangents directed into the
            // interval. Project onto the observed polarity and magnitude.
            let curve = u * u * ((1.0 + 2.0 * t) * a.0 + t * span * a.1)
                + t * t * ((1.0 + 2.0 * u) * b.0 + u * span * b.1);
            // For abrupt transitions, use a parabolic lower envelope. A
            // horizontal shoulder would otherwise reproduce the flat top.
            let floor = t * u * ((peak - a.0) * u + (peak - b.0) * t) / span;
            let excess = (curve - peak).max(floor);
            // Soft saturation guards long gaps without flattening the apex.
            let value = peak + excess / 1.0f64.hypot(excess / bound);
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
        for (n, i) in range.enumerate() {
            if n % 4096 == 0 {
                check(self.stop)?;
            }
            let x = self.pcm[i];
            if !x.is_finite() {
                return Err("Audio contains non-finite samples".into());
            }
            part.stats.input_peak = part.stats.input_peak.max(x.abs());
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
    let signal = Signal {
        pcm: samples,
        channels,
        settings,
        lift: 10f64.powf(settings.max_lift_db / 20.0) - 1.0,
        stop,
    };
    let parts = thread::scope(|scope| -> Result<Vec<Part>> {
        let mut tasks = Vec::new();
        tasks
            .try_reserve_exact(active - 1)
            .map_err(|e| e.to_string())?;
        let mut parts = Vec::new();
        parts.try_reserve_exact(active).map_err(|e| e.to_string())?;
        let len = signal.pcm.len();
        let boundary = |i: usize| i * (len / active) + i.min(len % active);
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
    })?;
    let mut total = Statistics {
        gain: 1.0,
        workers_used: active,
        ..Statistics::default()
    };
    for Part { stats, changes } in parts {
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
                for sample in block {
                    *sample *= total.gain;
                }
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
        assert_eq!(pcm, source);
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
}
