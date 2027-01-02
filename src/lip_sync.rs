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

