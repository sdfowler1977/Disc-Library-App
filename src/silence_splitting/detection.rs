//! All positions are half-open ranges of *sample frames* on the source clock.
use super::{check, Options, R};
use std::ops::Range;
use std::sync::atomic::AtomicBool;
use std::thread;

pub(super) type Span = Range<u64>;

pub(super) struct Analysis {
    pub gaps: Vec<Span>,
    pub audible: bool,
}

pub(super) fn frames(ms: u64, rate: u32, minimum: bool) -> u64 {
    let ticks = u128::from(ms) * u128::from(rate);
    let n = if minimum {
        ticks.div_ceil(1000)
    } else {
        ticks / 1000
    };
    u64::try_from(n).unwrap_or(u64::MAX)
}

/// Keep only confirmed gaps and the two unconfirmed runs at partition edges.
/// Thus a recording with frequent zero crossings doesn't generate one entry
/// for each crossing. An above-threshold sample in *any* channel ends a run.
pub(super) struct Detector {
    ceiling: f64,
    minimum: u64,
    first: u64,
    position: u64,
    quiet: Option<u64>,
    gaps: Vec<Span>,
}

impl Detector {
    pub(super) fn frame(&mut self, samples: impl Iterator<Item = f64>) -> R<()> {
        let mut silent = true;
        for sample in samples {
            if !sample.is_finite() {
                return Err("Non-finite audio sample".into());
            }
            silent &= sample.abs() <= self.ceiling;
        }
        if silent {
            self.quiet.get_or_insert(self.position);
        } else if let Some(start) = self.quiet.take() {
            if start == self.first || self.position - start >= self.minimum {
                self.gaps.push(start..self.position);
            }
        }
        self.position += 1;
        Ok(())
    }
}

pub(super) fn scan(
    count: u64,
    rate: u32,
    options: &Options,
    cancel: &AtomicBool,
    read: impl Fn(Span, &mut Detector) -> R<()> + Sync,
) -> R<Analysis> {
    let workers = options.workers;
    let minimum = frames(options.min_silence_ms, rate, true);
    let ceiling = 10f64.powf(options.threshold_db / 20.0);
    thread::scope(|scope| {
        let mut jobs = Vec::new();
        jobs.try_reserve_exact(workers)
            .map_err(|e| format!("Cannot allocate workers: {e}"))?;
        let boundary = |i: usize| (u128::from(count) * i as u128 / workers as u128) as u64;
        for i in 0..workers {
            check(cancel)?;
            let part = boundary(i)..boundary(i + 1);
            let read = &read;
            let worker = thread::Builder::new()
                .spawn_scoped(scope, move || -> R<_> {
                    let mut detector = Detector {
                        ceiling,
                        minimum,
                        first: part.start,
                        position: part.start,
                        quiet: None,
                        gaps: Vec::new(),
                    };
                    if !part.is_empty() {
                        read(part.clone(), &mut detector)?;
                    }
                    if detector.position != part.end {
                        return Err("Incomplete audio decode".into());
                    }
                    if let Some(start) = detector.quiet {
                        detector.gaps.push(start..part.end);
                    }
                    Ok(detector.gaps)
                })
                .map_err(|e| format!("Cannot start all {workers} analysis workers: {e}"))?;
            jobs.push(worker);
        }
        let mut gaps: Vec<Span> = Vec::new();
        for job in jobs {
            for gap in job.join().map_err(|_| "Audio worker failed")?? {
                if let Some(previous) = gaps.last_mut().filter(|p| p.end == gap.start) {
                    previous.end = gap.end;
                } else {
                    gaps.push(gap);
                }
            }
        }
        // A completely quiet source has no program to export even if the
        // recording itself is shorter than the minimum qualifying pause.
        let audible = !gaps.first().is_some_and(|g| g.start == 0 && g.end == count);
        gaps.retain(|g| g.end - g.start >= minimum);
        Ok(Analysis { gaps, audible })
    })
}

/// Divide overlapping padding at the midpoint. Suppress a cut that would
/// strand short material, leaving the original audio (including the pause)
/// intact across the suppressed boundary. Never discard a short utterance.
pub(super) fn segments(
    total: u64,
    gaps: &[Span],
    pad: u64,
    minimum: u64,
    trim_only: bool,
) -> Vec<Span> {
    let mut start = 0;
    let mut end = total;
    if let Some(head) = gaps.first().filter(|g| g.start == 0) {
        if head.end == total {
            return Vec::new();
        }
        start = head.end.saturating_sub(pad);
    }
    if let Some(tail) = gaps.last().filter(|g| g.end == total) {
        end = tail.start.saturating_add(pad).min(total);
    }
    if end - start < minimum {
        return Vec::new();
    }
    let mut result = Vec::new();
    if !trim_only {
        for gap in gaps.iter().filter(|g| g.start > 0 && g.end < total) {
            let middle = gap.start + (gap.end - gap.start) / 2;
            let out = gap.start.saturating_add(pad).min(middle);
            let next = gap.end.saturating_sub(pad).max(middle);
            if out - start >= minimum && end - next >= minimum {
                result.push(start..out);
                start = next;
            }
        }
    }
    result.push(start..end);
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn silence_splitting_keeps_exact_edges_and_never_duplicates_padding() {
        let gaps = [0..30, 100..161, 240..300];
        assert_eq!(segments(300, &gaps, 10, 0, false), [20..110, 151..250]);
        assert_eq!(segments(300, &gaps, u64::MAX, 0, false), [0..130, 130..300]);
        assert_eq!(segments(300, &gaps, 10, 0, true), [20..250]);
        assert_eq!(frames(1, 44100, true), 45);
        assert_eq!(frames(1, 44100, false), 44);
        assert_eq!(frames(u64::MAX, 48000, true), u64::MAX);
    }

    #[test]
    fn silence_splitting_merges_short_head_middle_and_tail_without_loss() {
        let gaps = [10..40, 120..180, 190..210, 360..390];
        assert_eq!(segments(400, &gaps, 0, 100, false), [0..120, 180..400]);
        assert!(segments(400, &gaps, 0, 401, false).is_empty());
        assert!(segments(400, &[0..400], 50, 0, false).is_empty());
        assert_eq!(segments(400, &[], 0, 400, false), [0..400]);
    }

    #[test]
    fn silence_splitting_cross_worker_runs_use_peak_of_all_channels() {
        let mut opts = Options {
            threshold_db: -20.,
            min_silence_ms: 5,
            min_segment_ms: 0,
            keep_silence_ms: 0,
            workers: 1,
            audio_track: 1,
        };
        for n in [1, 3, 17] {
            opts.workers = n;
            let gaps = scan(16, 1000, &opts, &AtomicBool::new(false), |part, d| {
                for i in part {
                    let frame = match i {
                        4..=8 => [0.1, -0.1],
                        3 | 9 => [0., -0.101],
                        14.. => [0.5, -0.5],
                        _ => [0., 0.],
                    };
                    d.frame(frame.into_iter())?;
                }
                Ok(())
            })
            .unwrap();
            assert!(gaps.audible);
            assert_eq!(gaps.gaps, [4..9]);

            let silent = scan(4, 1000, &opts, &AtomicBool::new(false), |part, d| {
                for _ in part {
                    d.frame([0.0].into_iter())?;
                }
                Ok(())
            })
            .unwrap();
            assert!(!silent.audible);
            assert!(silent.gaps.is_empty());
        }
    }
}
