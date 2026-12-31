//! Speech timing on the movie presentation clock. Positive lag means that
//! the sound arrives late. A correction reads that much further into the
//! original waveform, without altering the video clock or the sample rate.
mod alignment;
mod mouth;
mod timing;

pub use alignment::{estimate, measure, Estimate, Measurement, Observation};
pub use mouth::{MouthTracker, Picture};
use std::sync::atomic::{AtomicBool, Ordering};
pub use timing::{correct, correct_segments};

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
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Lag {
    pub offset_ms: f64,
    pub drift_ppm: f64,
}

impl Lag {
    pub fn at(self, ms: f64) -> f64 {
        self.offset_ms + ms * (self.drift_ppm * 1e-6)
    }

    /// An event seen at t should be heard at t + target. In the source it
    /// occurs at t + lag(t), even when the two clocks run at different rates.
    pub fn correction(self, target_ms: f64) -> Self {
        Self {
            offset_ms: self.at(-target_ms) - target_ms,
            drift_ppm: self.drift_ppm,
        }
    }
}

/// Optional user-specified timing segment for abrupt timing changes.
/// Lag inside a segment is anchored at `start_ms`:
/// `lag(t) = offset_ms + (t - start_ms) * drift_ppm * 1e-6`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentSpec {
    pub start_ms: f64,
    pub end_ms: f64,
    pub offset_ms: Option<f64>,
    pub drift_ppm: Option<f64>,
}

/// Resolved timing segment ready for piecewise audio correction.
/// `lag.offset_ms` is the lag at `start_ms`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SegmentPlan {
    pub start_ms: f64,
    pub end_ms: f64,
    pub lag: Lag,
}

impl SegmentPlan {
    pub fn correction(self, target_ms: f64) -> Self {
        Self {
            start_ms: self.start_ms,
            end_ms: self.end_ms,
            lag: self.lag.correction(target_ms),
        }
    }
}

pub fn validate_segments(segments: &[SegmentSpec]) -> R<()> {
    let mut prev_end: Option<f64> = None;
    for seg in segments {
        if !seg.start_ms.is_finite()
            || !seg.end_ms.is_finite()
            || seg.start_ms < 0.0
            || seg.end_ms <= seg.start_ms
        {
            return Err("Each timing segment needs 0 <= start_ms < end_ms".into());
        }
        if let Some(prev) = prev_end {
            if seg.start_ms < prev {
                return Err("Timing segments must be ordered and non-overlapping".into());
            }
        }
        if let Some(offset) = seg.offset_ms {
            if !offset.is_finite() {
                return Err("Segment offset_ms must be finite".into());
            }
        }
        if let Some(drift) = seg.drift_ppm {
            if !drift.is_finite() || drift <= -1e6 {
                return Err("Segment drift_ppm must be finite and preserve a forward clock".into());
            }
        }
        prev_end = Some(seg.end_ms);
    }
    Ok(())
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
    fn target_lag_is_on_the_presentation_clock_even_with_drift() {
        let detected = Lag {
            offset_ms: 100.,
            drift_ppm: 15000.,
        };
        for target in [-200., 160.] {
            let correction = detected.correction(target);
            for t in [0., 1_000., 90_000.] {
                assert!((target + correction.at(t + target) - detected.at(t)).abs() < 1e-9);
            }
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

    #[test]
    fn tracking_favors_the_moving_lips_over_a_dark_eye_line() {
        let mut tracker = MouthTracker::new(96, 112, 0, None).unwrap();
        for frame in 0usize..50 {
            let mut pixels = [212u8, 155, 120].repeat(96 * 112);
            let x = 44 + frame / 5;
            for row in 45..51 {
                for col in x - 17..x + 17 {
                    if col.abs_diff(x) > 4 {
                        pixels[(row * 96 + col) * 3..][..3].copy_from_slice(&[42, 33, 28]);
                    }
                }
            }
            for row in 66usize..74 {
                for col in x - 9..x + 9 {
                    let color = if row.abs_diff(70) < (frame / 3) % 4 {
                        [66, 26, 30]
                    } else {
                        [160, 72, 83]
                    };
                    pixels[(row * 96 + col) * 3..][..3].copy_from_slice(&color);
                }
            }
            let time = frame as f64 * 40.;
            tracker.measure(&pixels, time, time + 40.).unwrap();
            let r = tracker.region();
            assert!(((r.y + r.height / 2.) * 112. - 70.).abs() < 6., "{r:?}");
            assert!(((r.x + r.width / 2.) * 96. - x as f64).abs() < 6., "{r:?}");
        }
    }

    #[test]
    fn correct_segments_handles_abrupt_offset_jumps_and_validates_order() {
        assert!(validate_segments(&[
            SegmentSpec { start_ms: 500., end_ms: 1000., offset_ms: Some(0.), drift_ppm: None },
            SegmentSpec { start_ms: 400., end_ms: 900., offset_ms: Some(0.), drift_ppm: None },
        ])
        .is_err());
        assert!(validate_segments(&[SegmentSpec {
            start_ms: 100.,
            end_ms: 100.,
            offset_ms: None,
            drift_ppm: None,
        }])
        .is_err());

        // 2 seconds at 8000 Hz stereo = 16000 frames.
        // First half [0, 1000ms) has +100ms offset; second half [1000, 2000ms) jumps to -150ms.
        let frames = 16_000usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (i as f64) / (frames as f64);
            samples.push(v);
            samples.push(-v);
        }
        let plans = [
            SegmentPlan {
                start_ms: 0.,
                end_ms: 1000.,
                lag: Lag {
                    offset_ms: 100.,
                    drift_ppm: 0.,
                },
            },
            SegmentPlan {
                start_ms: 1000.,
                end_ms: 2000.,
                lag: Lag {
                    offset_ms: -150.,
                    drift_ppm: 0.,
                },
            },
        ];
        let out = correct_segments(
            voice(&samples),
            &plans,
            40.,
            8.,
            4.,
            &AtomicBool::new(false),
        )
        .unwrap();
        assert_eq!(out.len(), samples.len());
        // Inside segment 1 (frame 4000 = 500ms), +100ms = +800 frames => source frame 4800.
        assert!((out[4000 * 2] - samples[4800 * 2]).abs() < 1e-12);
        assert_eq!(out[4000 * 2], -out[4000 * 2 + 1]);
        // Inside segment 2 (frame 12000 = 1500ms), -150ms = -1200 frames => source frame 10800.
        assert!((out[12000 * 2] - samples[10800 * 2]).abs() < 1e-12);
        assert_eq!(out[12000 * 2], -out[12000 * 2 + 1]);
    }

    #[test]
    fn segment_boundary_fade_is_runtime_configurable_and_validated() {
        // 2 seconds at 8000 Hz stereo. Segment 2 starts at frame 8000 (1000ms);
        // its leading edge carries the boundary crossfade.
        let frames = 16_000usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = (i as f64) / (frames as f64);
            samples.push(v);
            samples.push(-v);
        }
        let plans = [
            SegmentPlan {
                start_ms: 0.,
                end_ms: 1000.,
                lag: Lag {
                    offset_ms: 100.,
                    drift_ppm: 0.,
                },
            },
            SegmentPlan {
                start_ms: 1000.,
                end_ms: 2000.,
                lag: Lag {
                    offset_ms: -150.,
                    drift_ppm: 0.,
                },
            },
        ];
        let cancel = || AtomicBool::new(false);
        let run = |fade: f64| {
            correct_segments(voice(&samples), &plans, 40., 8., fade, &cancel()).unwrap()
        };
        // The fade window is the first 8ms of segment 2 = 64 stereo frames.
        let hard = run(0.);
        let legacy = run(4.);
        let wider = run(8.);
        // A zero-length fade hard-cuts the seam; any positive fade blends it.
        assert_ne!(hard[8000 * 2..8064 * 2], legacy[8000 * 2..8064 * 2]);
        assert_ne!(legacy[8000 * 2..8064 * 2], wider[8000 * 2..8064 * 2]);
        // The former hard-coded 4ms ceiling made larger values inert; the
        // runtime setting must keep changing the output beyond it.
        assert_ne!(legacy, wider);
        // Beyond the waveform search radius the fade stays bounded by search_ms.
        assert_eq!(run(100.), wider);
        // Invalid fades are rejected before rendering.
        for bad in [-1., f64::NAN, f64::INFINITY] {
            let err = correct_segments(voice(&samples), &plans, 40., 8., bad, &cancel());
            assert!(err.is_err(), "fade {bad} accepted");
        }
    }

    #[test]
    fn segment_fade_uses_non_overlapping_geometry_without_quarter_cap() {
        // 30 ms at 8000 Hz stereo = 240 frames (3 segments of 80 frames = 10 ms each).
        let frames = 240usize;
        let mut samples = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let v = ((i + 1) as f64) / (frames as f64);
            samples.push(v);
            samples.push(-v);
        }
        let cancel = || AtomicBool::new(false);

        // Two-segment layout: segment 2 [10, 20ms) has only a leading fade_in, so its
        // geometric limit is the full segment length (10 ms = 80 frames), not 1/4 (2.5 ms).
        let two_seg = [
            SegmentPlan {
                start_ms: 0.,
                end_ms: 10.,
                lag: Lag { offset_ms: 2., drift_ppm: 0. },
            },
            SegmentPlan {
                start_ms: 10.,
                end_ms: 30.,
                lag: Lag { offset_ms: -2., drift_ppm: 0. },
            },
        ];
        let quarter = correct_segments(voice(&samples), &two_seg, 40., 20., 5., &cancel()).unwrap();
        let half = correct_segments(voice(&samples), &two_seg, 40., 20., 10., &cancel()).unwrap();
        let full = correct_segments(voice(&samples), &two_seg, 40., 20., 20., &cancel()).unwrap();
        assert_ne!(quarter, half);
        assert_ne!(half, full);

        // Standalone middle segment [10, 20ms) (80 frames) has both fade_in and fade_out,
        // so its non-overlapping geometric bound is seg_len / 2 = 40 frames (5 ms), not 1/4 (2.5 ms).
        let mid_only = [SegmentPlan {
            start_ms: 10.,
            end_ms: 20.,
            lag: Lag { offset_ms: 2., drift_ppm: 0. },
        }];
        let mid_quarter =
            correct_segments(voice(&samples), &mid_only, 40., 10., 2.5, &cancel()).unwrap();
        let mid_half =
            correct_segments(voice(&samples), &mid_only, 40., 10., 5.0, &cancel()).unwrap();
        let mid_over =
            correct_segments(voice(&samples), &mid_only, 40., 10., 10.0, &cancel()).unwrap();
        assert_ne!(mid_quarter, mid_half);
        assert_eq!(mid_half, mid_over);
    }
}
