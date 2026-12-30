//! Stereo imaging on the difference channel. All clocks and the sum channel
//! stay on the input sample grid, including through the crossover filters.

use std::sync::atomic::{AtomicBool, Ordering};
use std::thread;

type R<T> = Result<T, String>;
pub type Frame = [f64; 2];

#[derive(Clone, Copy, Debug)]
pub struct Controls {
    pub width: f64,
    pub low_width: f64,
    pub mid_width: f64,
    pub high_width: f64,
    pub low_crossover_hz: f64,
    pub high_crossover_hz: f64,
    /// Zero leaves bass alone. Otherwise the cutoff is the half-amplitude point.
    pub bass_mono_hz: f64,
    pub mix: f64,
    pub meter_window_ms: f64,
}

impl Controls {
    pub fn validate(&self) -> R<()> {
        for (name, value) in [
            ("width", self.width),
            ("low_width", self.low_width),
            ("mid_width", self.mid_width),
            ("high_width", self.high_width),
            ("bass_mono_hz", self.bass_mono_hz),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} must be finite and nonnegative"));
            }
        }
        if !(0.0..=1.0).contains(&self.mix) {
            return Err("mix must be between 0 (dry) and 1 (wet)".into());
        }
        if !(self.meter_window_ms.is_finite() && self.meter_window_ms > 0.0) {
            return Err("meter_window_ms must be positive".into());
        }
        if !(0.0 < self.low_crossover_hz
            && self.low_crossover_hz < self.high_crossover_hz
            && self.high_crossover_hz.is_finite())
        {
            return Err("Use 0 < low_crossover_hz < high_crossover_hz".into());
        }
        Ok(())
    }
}

pub fn checkpoint(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Relaxed) {
        return Err("Stereo widening cancelled".into());
    }
    Ok(())
}

fn side([l, r]: Frame) -> f64 {
    (l - r) * 0.5
}

/// A second-order Butterworth section in trapezoidal state-variable form.
/// Applying it forward and backward squares its magnitude and cancels its
/// phase. Initializing both integrators at equilibrium extends constant ends.
/// Each pass runs continuously over the track, never restarting at a job edge.
fn low_pass(samples: &mut [f64], hz: f64, rate: u32, cancel: &AtomicBool) -> R<()> {
    let g = (std::f64::consts::PI * (hz / f64::from(rate))).tan();
    let a = (1.0 + g * (g + std::f64::consts::SQRT_2)).recip();
    let b = g * a;
    let c = g * b;
    let pass = |start: f64, iter: &mut dyn Iterator<Item = &mut f64>| -> R<()> {
        let (mut band, mut low) = (0.0, start);
        for (i, x) in iter.enumerate() {
            if i % 4096 == 0 {
                checkpoint(cancel)?;
            }
            let delta = *x - low;
            let v = a * band + b * delta;
            *x = low + b * band + c * delta;
            band = 2.0 * v - band;
            low = 2.0 * *x - low;
        }
        Ok(())
    };
    pass(samples[0], &mut samples.iter_mut())?;
    pass(samples[samples.len() - 1], &mut samples.iter_mut().rev())
}

fn copy_band(input: &[f64], hz: f64, rate: u32, cancel: &AtomicBool) -> R<Vec<f64>> {
    let mut filtered = Vec::new();
    filtered
        .try_reserve_exact(input.len())
        .map_err(|e| e.to_string())?;
    filtered.extend_from_slice(input);
    low_pass(&mut filtered, hz, rate, cancel)?;
    Ok(filtered)
}

#[derive(Debug)]
pub struct Render {
    pub frames: Vec<Frame>,
    pub workers: usize,
    pub protected_frames: usize,
}

/// The full-band multiplier follows the three complementary gains. Band
/// weights are L, H-L and 1-H, so equal gains reconstruct the original side
/// exactly, independent of the crossover frequencies.
pub fn render(
    input: &[Frame],
    rate: u32,
    settings: Controls,
    workers: usize,
    cancel: &AtomicBool,
) -> R<Render> {
    checkpoint(cancel)?;
    settings.validate()?;
    if input.is_empty() || rate == 0 {
        return Err("An audio track with a positive rate and complete frames is required".into());
    }
    let nyquist = f64::from(rate) * 0.5;
    let bass = settings.bass_mono_hz;
    let low = settings.low_width - settings.mid_width;
    let high = settings.mid_width - settings.high_width;
    for (name, hz, active) in [
        ("bass_mono_hz", bass, true),
        ("low_crossover_hz", settings.low_crossover_hz, low != 0.0),
        ("high_crossover_hz", settings.high_crossover_hz, high != 0.0),
    ] {
        if active && hz >= nyquist {
            return Err(format!("{name} must be below Nyquist ({nyquist} Hz)"));
        }
    }
    let workers = if workers == 0 {
        crate::memory_budget::host_cpu_cores()
    } else {
        workers
    };
    let mut wet = Vec::new();
    wet.try_reserve_exact(input.len())
        .map_err(|e| e.to_string())?;
    for (i, &frame) in input.iter().enumerate() {
        if i % 4096 == 0 {
            checkpoint(cancel)?;
        }
        if frame.iter().any(|x| !x.is_finite()) || !side(frame).is_finite() {
            return Err(format!("Invalid stereo samples at frame {i}"));
        }
        wet.push(side(frame));
    }
    if bass > 0.0 && settings.mix != 0.0 {
        low_pass(&mut wet, bass, rate, cancel)?;
        for (value, &frame) in wet.iter_mut().zip(input) {
            *value = side(frame) - *value;
        }
    }
    let band = |gain: f64, hz| {
        if gain == 0.0 || settings.mix == 0.0 {
            Ok(Vec::new())
        } else {
            copy_band(&wet, hz, rate, cancel)
        }
    };
    let (lo, hi) = thread::scope(|scope| -> R<_> {
        let lower = || band(low, settings.low_crossover_hz);
        let upper = || band(high, settings.high_crossover_hz);
        if workers > 1 && low != 0.0 && high != 0.0 {
            let task = thread::Builder::new()
                .spawn_scoped(scope, lower)
                .map_err(|e| e.to_string())?;
            let h = upper()?;
            Ok((task.join().map_err(|_| "Crossover worker failed")??, h))
        } else {
            Ok((lower()?, upper()?))
        }
    })?;

    let mut frames = Vec::new();
    frames
        .try_reserve_exact(input.len())
        .map_err(|e| e.to_string())?;
    frames.resize(input.len(), [0.0; 2]);
    let mix_range = |start: usize, out: &mut [Frame]| -> R<usize> {
        let mut protected = 0;
        for (offset, frame) in out.iter_mut().enumerate() {
            if offset % 4096 == 0 {
                checkpoint(cancel)?;
            }
            let i = start + offset;
            let [l, r] = input[i];
            let dry = side(input[i]);
            let shaped = settings.high_width * wet[i]
                + low * lo.get(i).copied().unwrap_or(0.0)
                + high * hi.get(i).copied().unwrap_or(0.0);
            let processed = settings.width * shaped;
            let target = if settings.mix == 0.0 || dry == processed {
                dry
            } else {
                (1.0 - settings.mix) * dry + settings.mix * processed
            };
            let mid = (l + r) * 0.5;
            if !target.is_finite() || !mid.is_finite() {
                return Err(format!("Stereo gain overflow at frame {i}"));
            }
            // Reduce only the side when widening would exceed full scale.
            // Never lower an over-range floating-point source just for bypass.
            let available = (1.0 - mid.abs()).max(dry.abs());
            let safe = target.clamp(-available, available);
            protected += usize::from(safe != target);
            *frame = if safe == dry {
                [l, r]
            } else {
                [mid + safe, mid - safe]
            };
        }
        Ok(protected)
    };
    // Keep the caller busy as one worker. Partition the exact requested
    // team by frame index, even if a short final buffer leaves some idle.
    let jobs = workers;
    let protected_frames = thread::scope(|scope| -> R<usize> {
        let mut handles = Vec::new();
        handles
            .try_reserve_exact(jobs - 1)
            .map_err(|e| e.to_string())?;
        let mut rest = frames.as_mut_slice();
        let mut start = 0;
        for job in 1..jobs {
            checkpoint(cancel)?;
            let len = input.len() / jobs + usize::from(job <= input.len() % jobs);
            let (chunk, next) = rest.split_at_mut(len);
            rest = next;
            handles.push(
                thread::Builder::new()
                    .spawn_scoped(scope, move || mix_range(start, chunk))
                    .map_err(|e| format!("Cannot start stereo worker: {e}"))?,
            );
            start += len;
        }
        let mut protected = mix_range(start, rest)?;
        for handle in handles {
            protected += handle.join().map_err(|_| "Stereo worker failed")??;
        }
        Ok(protected)
    })?;
    Ok(Render {
        frames,
        workers: jobs,
        protected_frames,
    })
}

#[derive(Default, Debug, PartialEq)]
pub struct Meter {
    pub correlation: Option<f64>,
    pub minimum_correlation: Option<f64>,
    pub minimum_frame: Option<usize>,
    pub negative_windows: usize,
    pub windows: usize,
    pub mono_energy_fraction: Option<f64>,
    pub mid_rms: f64,
    pub side_rms: f64,
    pub peak: f64,
}

#[derive(Default)]
struct Energy {
    left: f64,
    right: f64,
    cross: f64,
    mid: f64,
    side: f64,
}

impl Energy {
    fn correlation(&self) -> Option<f64> {
        let norm = self.left.sqrt() * self.right.sqrt();
        (norm > 0.0).then(|| (self.cross / norm).clamp(-1.0, 1.0))
    }
}

/// Energy remaining in (L+R)/2 relative to the mean channel power. Silence
/// and zero-energy channels have no defined ratio or correlation.
pub fn meter(frames: &[Frame], window: usize, cancel: &AtomicBool) -> R<Meter> {
    let mut total = Energy::default();
    let mut result = Meter::default();
    for (index, chunk) in frames.chunks(window.max(1)).enumerate() {
        let mut sum = Energy::default();
        for (i, &[l, r]) in chunk.iter().enumerate() {
            if i % 4096 == 0 {
                checkpoint(cancel)?;
            }
            sum.left += l * l;
            sum.right += r * r;
            sum.cross += l * r;
            sum.mid += (l + r).powi(2) * 0.25;
            sum.side += (l - r).powi(2) * 0.25;
            result.peak = result.peak.max(l.abs()).max(r.abs());
        }
        result.windows += 1;
        if let Some(value) = sum.correlation() {
            if result.minimum_correlation.is_none_or(|min| value < min) {
                result.minimum_correlation = Some(value);
                result.minimum_frame = Some(index * window);
            }
            result.negative_windows += usize::from(value < 0.0);
        }
        total.left += sum.left;
        total.right += sum.right;
        total.cross += sum.cross;
        total.mid += sum.mid;
        total.side += sum.side;
    }
    let energy = total.mid + total.side;
    if !energy.is_finite() {
        return Err("Stereo metering overflow".into());
    }
    result.correlation = total.correlation();
    result.mono_energy_fraction = (energy > 0.0).then(|| total.mid / energy);
    let n = frames.len().max(1) as f64;
    result.mid_rms = (total.mid / n).sqrt();
    result.side_rms = (total.side / n).sqrt();
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn controls() -> Controls {
        Controls {
            width: 1.0,
            low_width: 1.0,
            mid_width: 1.0,
            high_width: 1.0,
            low_crossover_hz: 200.,
            high_crossover_hz: 2000.,
            bass_mono_hz: 0.,
            mix: 1.,
            meter_window_ms: 100.,
        }
    }
    const RATE: u32 = 48000;
    fn tone(hz: f64) -> Vec<Frame> {
        (0..RATE)
            .map(|i| {
                let t = f64::from(i) * std::f64::consts::TAU / f64::from(RATE);
                let mid = (t * 444.).sin() * 0.2;
                let s = (t * hz).sin() * 0.1;
                [mid + s, mid - s]
            })
            .collect()
    }
    fn run(input: &[Frame], c: Controls, workers: usize) -> Render {
        render(input, RATE, c, workers, &AtomicBool::new(false)).unwrap()
    }

    #[test]
    fn width_mix_and_fold_down() {
        let x = [[0.3, 0.1], [-0.4, 0.4], [0.8, 0.8], [-0.0, 0.]];
        let c = controls();
        assert_eq!(run(&x, c, 1).frames, x);
        assert_eq!(run(&x, c, 7).workers, 7);
        assert_eq!(
            run(
                &x,
                Controls {
                    width: 9.,
                    bass_mono_hz: 110.,
                    mix: 0.,
                    ..c
                },
                2
            )
            .frames,
            x
        );
        let y = run(
            &x,
            Controls {
                width: 2.,
                mix: 0.5,
                ..c
            },
            3,
        );
        assert!((y.frames[0][0] - 0.35).abs() < 1e-15);
        for (before, after) in x.iter().zip(y.frames) {
            assert!((before[0] + before[1] - after[0] - after[1]).abs() < 1e-15);
        }
        assert!(run(&x, Controls { width: 0., ..c }, 1)
            .frames
            .iter()
            .all(|[l, r]| l == r));
    }

    #[test]
    fn neutral_width_is_exact_even_at_fractional_mix() {
        let input = tone(1700.);
        let result = run(
            &input,
            Controls {
                mix: 0.37,
                ..controls()
            },
            3,
        );
        assert_eq!(result.frames, input);
    }

    #[test]
    fn bands_have_independent_gains_without_delay_or_worker_seams() {
        let c = Controls {
            low_width: 0.5,
            mid_width: 1.5,
            high_width: 2.,
            ..controls()
        };
        for (hz, gain) in [(20., 0.5), (632., 1.5), (12000., 2.)] {
            let x = tone(hz);
            let y = run(&x, c, 5);
            assert_eq!(y.frames, run(&x, c, 1).frames);
            for i in 3000..45000 {
                assert!(
                    (side(y.frames[i]) - side(x[i]) * gain).abs() < 0.001,
                    "tone {hz} frame {i}"
                );
            }
        }
    }

    #[test]
    fn centered_bass_keeps_treble_and_channel_sum() {
        let c = Controls {
            bass_mono_hz: 120.,
            ..controls()
        };
        for hz in [20., 3000.] {
            let x = tone(hz);
            let y = run(&x, c, 4);
            for i in 3000..45000 {
                let s = if hz < 100. { 0. } else { side(x[i]) };
                assert!((side(y.frames[i]) - s).abs() < 0.0001);
                assert!((y.frames[i][0] + y.frames[i][1] - x[i][0] - x[i][1]).abs() < 1e-14);
            }
        }
    }

    #[test]
    fn overload_keeps_the_center_and_reports_protection() {
        let y = run(
            &[[0.8, 0.2], [-0.8, -0.2]],
            Controls {
                width: 20.,
                ..controls()
            },
            1,
        );
        assert_eq!(y.frames, [[1., 0.], [-1., 0.]]);
        assert_eq!(y.protected_frames, 2);
    }

    #[test]
    fn mono_meter_distinguishes_cancellation_from_silence_and_localizes_it() {
        let read = |x: &[Frame]| meter(x, 2, &AtomicBool::new(false)).unwrap();
        assert_eq!(read(&[[0.; 2]; 4]).correlation, None);
        assert_eq!(read(&[[0.; 2]; 4]).mono_energy_fraction, None);
        assert_eq!(read(&[[1., -1.]; 2]).mono_energy_fraction, Some(0.));
        assert_eq!(read(&[[1., 1.]; 2]).mono_energy_fraction, Some(1.));
        let m = read(&[[1., 1.], [1., 1.], [1., -1.], [-1., 1.], [0., 0.]]);
        assert_eq!(m.correlation, Some(0.));
        assert_eq!(m.minimum_frame, Some(2));
        assert_eq!(m.negative_windows, 1);
        assert_eq!(m.windows, 3);
        assert!(m.minimum_correlation.unwrap() < -0.999);
    }

    #[test]
    fn invalid_controls_samples_and_cancellation_are_errors() {
        let c = controls();
        for bad in [
            Controls {
                width: f64::NAN,
                ..c
            },
            Controls { mix: -1., ..c },
            Controls {
                low_crossover_hz: 2500.,
                ..c
            },
            Controls {
                bass_mono_hz: 24000.,
                ..c
            },
            Controls {
                high_width: 2.,
                high_crossover_hz: 30000.,
                ..c
            },
        ] {
            assert!(render(&[[0.; 2]], RATE, bad, 2, &AtomicBool::new(false)).is_err());
        }
        assert!(render(&[[f64::INFINITY, 0.]], RATE, c, 1, &AtomicBool::new(false)).is_err());
        assert!(render(&[[0.; 2]], RATE, c, 1, &AtomicBool::new(true))
            .unwrap_err()
            .contains("cancelled"));
    }
}
