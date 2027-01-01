use super::{check, storage, Analysis, AtomicBool, Audio, Lag, Picture, R};
use crate::media_pipeline::{active_topology, compute::parallel_map_workers};
use crate::memory_budget::BudgetLease;

#[derive(Clone, Copy, Debug)]
pub struct Observation {
    pub time_ms: f64,
    pub lag_ms: f64,
    pub confidence: f64,
}

#[derive(Debug)]
pub struct Estimate {
    pub lag: Lag,
    /// Best single translation of the entire clip, independent of the fit.
    pub constant_ms: f64,
    pub confidence: f64,
    pub observations: Vec<Observation>,
    pub workers: usize,
}

/// Integrated band power, sampled at sub-picture intervals. Prefix differences
/// give the energy over any display interval, including variable frame rates.
struct Envelope {
    power: Vec<f64>,
    start_ms: f64,
    step_ms: f64,
    noise: f64,
    _lease: BudgetLease,
}

impl Envelope {
    fn new(audio: Audio<'_>, settings: Analysis, cancel: &AtomicBool) -> R<Self> {
        let rate = audio.rate as f64;
        // Nyquist-Shannon sampling theorem: discrete-time frequency cannot exceed fs / 2.
        if settings.speech_low_hz >= rate / 2. {
            return Err("Speech band lies above the audio Nyquist frequency".into());
        }
        let frames = audio.samples.len() / audio.channels;
        // Discrete envelope bin spans at least 1 audio frame and at most the full track.
        let size = ((settings.step_ms * rate / 1000.).floor() as usize)
            .max(1)
            .min(frames);
        let count = frames.div_ceil(size);
        let lease = BudgetLease::reserve(
            "lip_sync:envelope",
            (count as u64 + 1).saturating_mul(16),
            false,
        )?;
        let mut power = storage(count + 1, 0.)?;
        let mut state = storage(audio.channels, [0.; 2])?;
        let pole = |hz: f64| 1. - (-std::f64::consts::TAU * hz / rate).exp();
        let low = pole(settings.speech_low_hz);
        // Nyquist-Shannon sampling theorem: cap upper band edge at Nyquist (fs / 2).
        let high = pole(settings.speech_high_hz.min(rate / 2.));
        for (i, block) in audio.samples.chunks(size * audio.channels).enumerate() {
            if i % 128 == 0 {
                check(cancel)?;
            }
            let mut sum = 0.;
            for frame in block.chunks_exact(audio.channels) {
                for (&x, s) in frame.iter().zip(&mut state) {
                    // Independent channel filters prevent phase cancellation
                    // when a dialogue channel has inverted polarity.
                    s[0] += low * (x - s[0]);
                    s[1] += high * (x - s[0] - s[1]);
                    sum += s[1] * s[1];
                }
            }
            power[i + 1] = power[i] + sum / (size * audio.channels) as f64;
            if !power[i + 1].is_finite() {
                return Err("Invalid audio sample".into());
            }
        }
        let mut levels: Vec<_> = power.windows(2).map(|v| v[1] - v[0]).collect();
        let (_, floor, _) = levels.select_nth_unstable_by(count / 10, f64::total_cmp);
        let noise = *floor * (1. - settings.sensitivity);
        Ok(Self {
            power,
            start_ms: audio.start_ms,
            step_ms: 1000. * size as f64 / rate,
            noise,
            _lease: lease,
        })
    }

    fn integral(&self, tick: f64) -> f64 {
        let i = tick as usize;
        let start = self.power[i];
        if i + 1 == self.power.len() {
            start
        } else {
            start + (self.power[i + 1] - start) * tick.fract()
        }
    }

    fn activity(&self, picture: Picture, lag_ms: f64) -> Option<f64> {
        let a = (picture.start_ms + lag_ms - self.start_ms) / self.step_ms;
        let b = (picture.end_ms + lag_ms - self.start_ms) / self.step_ms;
        if a < 0. || b > (self.power.len() - 1) as f64 || b <= a {
            return None;
        }
        let power = (self.integral(b) - self.integral(a)) / (b - a);
        // Compress the dynamic range so stressed syllables do not dominate.
        // Physical signal power after noise-floor subtraction is non-negative (>= 0).
        Some((power - self.noise).max(0.).sqrt().sqrt())
    }
}

#[derive(Default)]
struct Correlation {
    n: f64,
    x: f64,
    y: f64,
    xx: f64,
    yy: f64,
    xy: f64,
}

impl Correlation {
    fn add(&mut self, x: f64, y: f64) {
        self.n += 1.;
        self.x += x;
        self.y += y;
        self.xx += x * x;
        self.yy += y * y;
        self.xy += x * y;
    }

    fn value(&self, floor: f64) -> f64 {
        let xx = self.n * self.xx - self.x * self.x;
        let yy = self.n * self.yy - self.y * self.y;
        if xx <= (self.n * floor).powi(2) || yy <= f64::EPSILON * self.y * self.y {
            return 0.;
        }
        // Cauchy-Schwarz inequality bounds Pearson correlation r to [-1, 1];
        // clamp guards IEEE 754 rounding drift at the endpoints.
        ((self.n * self.xy - self.x * self.y) / (xx * yy).sqrt()).clamp(-1., 1.)
    }
}

fn score(
    pictures: &[Picture],
    envelope: &Envelope,
    lag: Lag,
    sensitivity: f64,
    cancel: &AtomicBool,
) -> R<f64> {
    let mut opening = Correlation::default();
    let mut motion = Correlation::default();
    let mut change = Correlation::default();
    let mut last: Option<f64> = None;
    for (index, &p) in pictures.iter().enumerate() {
        if index % 1024 == 0 {
            check(cancel)?;
        }
        let Some(level) = envelope.activity(p, lag.at((p.start_ms + p.end_ms) / 2.)) else {
            last = None;
            continue;
        };
        opening.add(p.aperture, level);
        if let Some(before) = last {
            motion.add(p.motion, level);
            change.add(p.motion, (level - before).abs());
        }
        last = Some(level);
    }
    // Require at least 6 displayed pictures (>= 5 inter-frame motion pairs,
    // df = n - 2 >= 3 for Pearson correlation) and at least 50% window overlap.
    if opening.n < 6. || opening.n < pictures.len() as f64 / 2. {
        return Ok(0.);
    }
    let floor = (1. - sensitivity).powi(2) / 128.;
    // Depending on the lighting and visible teeth, an opening can expose
    // either a dark cavity or a bright surface. Motion is polarity independent.
    let a = opening.value(floor).abs();
    let m = motion.value(floor);
    let d = change.value(floor);
    // Aperture follows vocal energy. Frame differences can instead follow
    // energy changes (closures) or sustained articulation during speech.
    Ok(a.max(0.8 * a + 0.2 * d.max(0.))
        .max(0.75 * m + 0.25 * a)
        .max(0.8 * d)
        * (opening.n / pictures.len() as f64).sqrt())
}

fn peak(values: &[f64], step: f64, time_ms: f64, period: f64) -> Observation {
    let center = values.len() / 2;
    let mut best = center;
    for (i, &v) in values.iter().enumerate() {
        if v > values[best] {
            best = i;
        }
    }
    let maximum = values[best];
    let mut position = best as f64;
    if best > 0 && best + 1 < values.len() {
        let (a, b) = (values[best - 1], values[best + 1]);
        let curvature = 2. * maximum - a - b;
        if curvature > 0. {
            position += 0.5 * (b - a) / curvature;
        }
    }
    let alternative = values
        .iter()
        .enumerate()
        .filter(|(i, _)| i.abs_diff(best) as f64 * step > 2. * period)
        .map(|(_, v)| *v)
        .fold(0., f64::max);
    // Normalized [0, 1] confidence: convex combination of peak correlation [0, 1]
    // and non-negative prominence margin [0, 1], clamped for IEEE 754 rounding.
    let confidence = (maximum * 0.5 + (maximum - alternative).max(0.) * 0.5).clamp(0., 1.);
    Observation {
        time_ms,
        lag_ms: (position - center as f64) * step,
        confidence,
    }
}

fn median(values: &mut [f64]) -> f64 {
    let mid = values.len() / 2;
    *values.select_nth_unstable_by(mid, f64::total_cmp).1
}

/// A median of slopes between early and late observations gives an initial
/// line without quadratic storage. Refit with bounded influence from outliers.
fn fit(points: &[Observation], tolerance: f64) -> Lag {
    let span = points.len() / 2;
    let mut slopes: Vec<_> = points
        .iter()
        .zip(&points[span..])
        .map(|(a, b)| (b.lag_ms - a.lag_ms) / (b.time_ms - a.time_ms))
        .collect();
    let slope = median(&mut slopes);
    let mut offsets: Vec<_> = points
        .iter()
        .map(|p| p.lag_ms - slope * p.time_ms)
        .collect();
    let mut line = Lag {
        offset_ms: median(&mut offsets),
        drift_ppm: slope * 1e6,
    };
    for _ in 0..3 {
        let (mut weight, mut x, mut y, mut xx, mut xy) = (0., 0., 0., 0., 0.);
        for p in points {
            let error = (p.lag_ms - line.at(p.time_ms)) / tolerance;
            let w = p.confidence.powi(2) / (1. + error * error);
            weight += w;
            x += w * p.time_ms;
            y += w * p.lag_ms;
            xx += w * p.time_ms * p.time_ms;
            xy += w * p.time_ms * p.lag_ms;
        }
        let denom = weight * xx - x * x;
        if denom <= 0. {
            break;
        }
        let slope = (weight * xy - x * y) / denom;
        line = Lag {
            offset_ms: (y - x * slope) / weight,
            drift_ppm: slope * 1e6,
        };
    }
    line
}

/// Estimate audio lag from the actual decoded presentation intervals. The
/// global peak is always evaluated, even if local windows are too short or
/// too ambiguous to support a drift model.
pub fn estimate(
    pictures: &[Picture],
    audio: Audio<'_>,
    settings: Analysis,
    cancel: &AtomicBool,
) -> R<Estimate> {
    match measure(pictures, audio, settings, cancel)? {
        Measurement::Match(estimate) => Ok(estimate),
        Measurement::Inconclusive(reason) => Err(reason),
    }
}

/// A manual timing decision can still be applied to a valid movie without
/// usable articulation. Decoder failures and cancellation are always errors.
pub enum Measurement {
    Match(Estimate),
    Inconclusive(String),
}

pub fn measure(
    pictures: &[Picture],
    audio: Audio<'_>,
    settings: Analysis,
    cancel: &AtomicBool,
) -> R<Measurement> {
    check(cancel)?;
    settings.validate()?;
    audio.validate()?;
    if pictures.iter().any(|p| {
        !p.start_ms.is_finite()
            || !p.end_ms.is_finite()
            || p.end_ms <= p.start_ms
            || !p.aperture.is_finite()
            || !p.motion.is_finite()
    }) || pictures.windows(2).any(|p| p[1].start_ms < p[0].end_ms)
    {
        return Err("Mouth analysis requires ordered presentation intervals".into());
    }
    // Minimum 6 displayed pictures yields >= 5 inter-frame motion pairs (df >= 3).
    if pictures.len() < 6 {
        return Ok(Measurement::Inconclusive(
            "Mouth analysis needs six displayed pictures".into(),
        ));
    }
    let start = pictures[0].start_ms;
    let end = pictures.last().unwrap().end_ms;
    let period = (end - start) / pictures.len() as f64;
    let envelope = Envelope::new(audio, settings, cancel)?;
    let audio_end = audio.start_ms
        + audio.samples.len() as f64 / audio.channels as f64 * 1000. / audio.rate as f64;
    // Exact temporal overlap bound: lags beyond max(|end - audio_start|, |audio_end - start|)
    // leave zero overlap between video and audio.
    let limit = settings
        .max_offset_ms
        .min((end - audio.start_ms).abs().max((audio_end - start).abs()));
    // Discrete audio temporal resolution limit: 1 sample period = 1000 / fs ms, with >= 1 lag bin per side.
    let side = (limit / settings.step_ms.max(1000. / audio.rate as f64))
        .ceil()
        .max(1.) as usize;
    let n = side
        .checked_mul(2)
        .and_then(|v| v.checked_add(1))
        .ok_or("Lag search size overflow")?;
    let step = limit / side as f64;
    let mut windows = vec![(0, pictures.len())];
    if end - start > settings.window_ms {
        let mut first = 0;
        while first < pictures.len() {
            let t = pictures[first].start_ms;
            let last = pictures.partition_point(|p| p.start_ms < t + settings.window_ms);
            if last >= first + 6 {
                windows.push((first, last));
            }
            if last == pictures.len() {
                break;
            }
            first = pictures
                .partition_point(|p| p.start_ms < t + settings.window_ms / 2.)
                .max(first + 1);
        }
    }
    let topology = active_topology(false);
    let workers = if settings.workers == 0 {
        topology.default_workers
    } else {
        settings.workers
    };
    let bytes = (n as u64)
        .checked_mul(96 + 8 * windows.len() as u64)
        .ok_or("Lag storage overflow")?;
    let _budget = BudgetLease::reserve("lip_sync:correlation", bytes, false)?;
    let mut offsets = storage(n, 0.)?;
    for (i, v) in offsets.iter_mut().enumerate() {
        *v = (i as f64 - side as f64) * step;
    }
    let (results, receipt) = parallel_map_workers(
        &topology,
        "lip_sync_correction",
        workers,
        settings.workers != 0,
        &offsets,
        |&offset_ms| {
            let lag = Lag {
                offset_ms,
                drift_ppm: 0.,
            };
            windows
                .iter()
                .map(|&(a, b)| {
                    score(
                        &pictures[a..b],
                        &envelope,
                        lag,
                        settings.sensitivity,
                        cancel,
                    )
                })
                .collect::<R<Vec<_>>>()
        },
    );
    check(cancel)?;
    let scores = results.into_iter().collect::<R<Vec<_>>>()?;
    let mut observations = Vec::new();
    for (index, &(first, last)) in windows.iter().enumerate() {
        let center = (pictures[first].start_ms + pictures[last - 1].end_ms) / 2.;
        let values: Vec<_> = scores.iter().map(|s| s[index]).collect();
        observations.push(peak(&values, step, center, period));
    }
    let global = observations.remove(0);
    let mut lag = Lag {
        offset_ms: global.lag_ms,
        drift_ppm: 0.,
    };
    let mut confidence = global.confidence;
    let fixed = score(pictures, &envelope, lag, settings.sensitivity, cancel)?;
    if observations.len() >= 3 {
        // Agreement across windows lends support to a broad global peak.
        // A repeated gesture with inconsistent local lags earns no such credit.
        let agreeing = observations
            .iter()
            .filter(|p| {
                p.confidence > 0. && (p.lag_ms - global.lag_ms).abs() <= 2. * period.max(step)
            })
            .count();
        if agreeing >= 3 {
            confidence +=
                (fixed - confidence).max(0.) * agreeing as f64 / observations.len() as f64;
        }
    }
    let reliable: Vec<_> = observations
        .iter()
        .copied()
        .filter(|p| p.confidence > 0. && p.confidence >= settings.min_confidence)
        .collect();
    // Linear drift regression (offset + slope * t) has 2 parameters and requires
    // at least 3 observations (df = n - 2 >= 1) to estimate slope and outliers.
    if reliable.len() >= 3 {
        let mut line = fit(&reliable, period.max(step));
        let across = (line.at(end) - line.at(start)).abs();
        // Forward-time clock invariant: slope = 1 + drift_ppm * 1e-6 > 0 => drift_ppm > -1_000_000 ppm.
        if line.drift_ppm > -1e6
            && across >= step
            && line.at(start).abs() <= settings.max_offset_ms
            && line.at(end).abs() <= settings.max_offset_ms
        {
            let mut fitted = score(pictures, &envelope, line, settings.sensitivity, cancel)?;
            // Window centres approximate the time of articulation. Refine
            // both endpoints against all display intervals so a syllable near
            // one edge of a window does not bias the slope.
            let mut radius = period / 2.;
            while radius >= step / 2. {
                let (a, b) = (line.at(start), line.at(end));
                for left in [a - radius, a, a + radius] {
                    for right in [b - radius, b, b + radius] {
                        let slope = (right - left) / (end - start);
                        if slope <= -1. || left.abs().max(right.abs()) > settings.max_offset_ms {
                            continue;
                        }
                        let trial = Lag {
                            offset_ms: left - slope * start,
                            drift_ppm: slope * 1e6,
                        };
                        let value =
                            score(pictures, &envelope, trial, settings.sensitivity, cancel)?;
                        if value > fitted {
                            line = trial;
                            fitted = value;
                        }
                    }
                }
                radius *= 0.5;
            }
            // Prefer a single translation unless the extra degree of freedom
            // improves correlation by more than its estimated sampling error.
            if fitted > fixed + (1. - fixed * fixed) / (pictures.len() as f64).sqrt() {
                lag = line;
                let evidence =
                    reliable.iter().map(|p| p.confidence).sum::<f64>() / reliable.len() as f64;
                confidence = fitted.min(evidence);
            }
        }
    }
    if confidence <= 0. || confidence < settings.min_confidence {
        return Ok(Measurement::Inconclusive(format!(
            "Insufficient matching mouth motion and speech activity (confidence {confidence:.3})"
        )));
    }
    Ok(Measurement::Match(Estimate {
        lag,
        constant_ms: global.lag_ms,
        confidence,
        observations,
        workers: receipt.threads,
    }))
}
