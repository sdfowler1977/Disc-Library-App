//! Speech timing on the movie presentation clock. Positive lag means that
//! the sound arrives late. A correction reads that much further into the
//! original waveform, without altering the video clock or the sample rate.
mod alignment;
mod mouth;
mod timing;

pub use alignment::{estimate, Estimate, Observation};
pub use mouth::{MouthTracker, Picture};
use std::sync::atomic::{AtomicBool, Ordering};
pub use timing::correct;

type R<T> = Result<T, String>;

#[derive(Clone, Copy, Debug)]
pub struct Region {
    pub x: f64,
    pub y: f64,
    pub width: f64,
    pub height: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Analysis {
    pub sensitivity: f64,
    pub max_offset_ms: f64,
    pub step_ms: f64,
    pub window_ms: f64,
    pub min_confidence: f64,
    pub speech_low_hz: f64,
    pub speech_high_hz: f64,
    pub workers: usize,
}

impl Analysis {
    pub fn validate(&self) -> R<()> {
        for (key, v) in [
            ("sensitivity", self.sensitivity),
            ("min_confidence", self.min_confidence),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        for (key, v) in [
            ("max_offset_ms", self.max_offset_ms),
            ("window_ms", self.window_ms),
            ("step_ms", self.step_ms),
        ] {
            if !v.is_finite() || v <= 0.0 {
                return Err(format!("{key} must be positive"));
            }
        }
        if !self.speech_low_hz.is_finite()
            || !self.speech_high_hz.is_finite()
            || self.speech_low_hz < 0.0
            || self.speech_high_hz <= self.speech_low_hz
        {
            return Err("Speech band needs 0 ≤ speech_low_hz < speech_high_hz".into());
        }
        Ok(())
    }
}

/// Milliseconds of lag at presentation time zero and its rate of change.
/// A thousand ppm adds one millisecond of lag every second.
#[derive(Clone, Copy, Default, Debug)]
pub struct Lag {
    pub offset_ms: f64,
    pub drift_ppm: f64,
}

impl Lag {
    pub fn at(self, ms: f64) -> f64 {
        self.offset_ms + ms * (self.drift_ppm * 1e-6)
    }
}

#[derive(Clone, Copy)]
pub struct Audio<'a> {
    pub samples: &'a [f64],
    pub channels: usize,
    pub rate: u32,
    /// Presentation time of the first sample in this buffer.
    pub start_ms: f64,
}

impl Audio<'_> {
    fn validate(self) -> R<()> {
        if self.rate == 0
            || self.channels == 0
            || self.samples.is_empty()
            || self.samples.len() % self.channels != 0
            || !self.start_ms.is_finite()
        {
            return Err("The audio track needs complete sample frames and a valid clock".into());
        }
        Ok(())
    }
}

fn check(cancel: &AtomicBool) -> R<()> {
    if cancel.load(Ordering::Acquire) {
        Err("Lip-sync correction cancelled".into())
    } else {
        Ok(())
    }
}

fn storage<T: Clone>(len: usize, value: T) -> R<Vec<T>> {
    let mut data = Vec::new();
    data.try_reserve_exact(len)
        .map_err(|_| "Insufficient memory for speech timing")?;
    data.resize(len, value);
    Ok(data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::TAU;

    fn voice(samples: &[f64]) -> Audio<'_> {
        Audio {
            samples,
            rate: 8000,
            channels: 2,
            start_ms: 0.,
        }
    }
    fn options() -> Analysis {
        Analysis {
            sensitivity: 0.7,
            max_offset_ms: 500.,
            step_ms: 5.,
            window_ms: 2400.,
            min_confidence: 0.25,
            speech_low_hz: 100.,
            speech_high_hz: 3500.,
            workers: 0,
        }
    }

    #[test]
    fn signed_offsets_are_sample_exact_and_zero_fill_only_exposed_edges() {
        let samples = [1., -1., 2., -2., 3., -3., 4., -4.];
        let shift = |offset_ms| {
            correct(
                voice(&samples),
                Lag {
                    offset_ms,
                    drift_ppm: 0.,
                },
                40.,
                8.,
                &AtomicBool::new(false),
            )
            .unwrap()
        };
        assert_eq!(shift(0.125), [2., -2., 3., -3., 4., -4., 0., 0.]);
        assert_eq!(shift(-0.25), [0., 0., 0., 0., 1., -1., 2., -2.]);
        assert_eq!(shift(0.), samples);
    }

    #[test]
    fn drift_keeps_tone_pitch_and_stereo_phase() {
        let samples: Vec<_> = (0..32000)
            .flat_map(|i| {
                let x = (TAU * 200. * i as f64 / 8000.).sin() * 0.8;
                [x, -x]
            })
            .collect();
        for ppm in [-50000., 50000.] {
            let rendered = correct(
                voice(&samples),
                Lag {
                    offset_ms: 0.,
                    drift_ppm: ppm,
                },
                40.,
                8.,
                &AtomicBool::new(false),
            )
            .unwrap();
            assert_eq!(rendered.len(), samples.len());
            assert!(rendered.chunks_exact(2).all(|f| f[0] == -f[1]));
            let crossings = rendered[8000..56000]
                .windows(3)
                .step_by(2)
                .filter(|p| p[0] < 0. && p[2] >= 0.)
                .count();
            assert!(
                crossings.abs_diff(600) <= 2,
                "{ppm} ppm: {crossings} cycles"
            );
        }
    }

    fn articulation(t: f64) -> f64 {
        if t < 0. {
            return 0.;
        }
        let group = (t / 130.) as usize;
        let v = (group * group * 7 + group * 79 + 3) % 113;
        if v < 38 {
            0.
        } else {
            (v as f64 / 113.).powi(2)
        }
    }

    #[test]
    fn estimates_signed_lag_and_gradual_drift_from_mouth_pixels_and_band_energy() {
        let mut tracker = MouthTracker::new(96, 72, 0, None).unwrap();
        let mut pictures = Vec::new();
        for frame in 0..300 {
            let t = frame as f64 * 40.;
            let mut rgb = [210u8; 96 * 72 * 3];
            let height = (articulation(t + 20.) * 7.).round() as usize;
            for y in 47 - height..=47 + height {
                for x in 36..60 {
                    rgb[(y * 96 + x) * 3..][..3].fill(18);
                }
            }
            pictures.push(tracker.measure(&rgb, t, t + 40.).unwrap());
        }
        for (offset, ppm) in [(-180., 0.), (135., 13000.), (200., -14000.)] {
            let samples: Vec<_> = (0..96000)
                .flat_map(|i| {
                    let x = articulation((i as f64 / 8. - offset) / (1. + ppm * 1e-6))
                        * (TAU * 325. * i as f64 / 8000.).sin();
                    [x, -x]
                })
                .collect();
            let e = estimate(
                &pictures,
                voice(&samples),
                options(),
                &AtomicBool::new(false),
            )
            .unwrap();
            assert!((e.lag.offset_ms - offset).abs() < 26., "{e:?}");
            assert!((e.lag.drift_ppm - ppm).abs() < 2400., "{e:?}");
            let mut serial = options();
            serial.workers = 1;
            let other =
                estimate(&pictures, voice(&samples), serial, &AtomicBool::new(false)).unwrap();
            assert_eq!(e.lag.offset_ms, other.lag.offset_ms);
            assert_eq!(e.lag.drift_ppm, other.lag.drift_ppm);
            assert_eq!(other.workers, 1);
        }
    }

    #[test]
    fn silence_static_input_and_cancellation_are_scoped_errors() {
        let samples = vec![0.; 32000];
        let pictures: Vec<_> = (0..50)
            .map(|i| Picture {
                start_ms: i as f64 * 40.,
                end_ms: (i + 1) as f64 * 40.,
                aperture: 0.1,
                motion: 0.,
            })
            .collect();
        let cancel = AtomicBool::new(false);
        assert!(estimate(&pictures, voice(&samples), options(), &cancel)
            .unwrap_err()
            .contains("Insufficient"));
        cancel.store(true, Ordering::Release);
        assert!(correct(voice(&samples), Lag::default(), 40., 6., &cancel)
            .unwrap_err()
            .contains("cancelled"));
        assert!(estimate(&pictures, voice(&samples), options(), &cancel)
            .unwrap_err()
            .contains("cancelled"));
    }
}
