//! Shot analysis and correction for faded recordings. All estimates use the
//! source signal's own code range. Only coefficients cross a shot boundary.
//! The decoder can discard each picture as soon as it has been measured.

use crate::media_pipeline::compute::{parallel_map_workers, ComputeTopology};
use crate::time_remap::{ChromaSubsampling, YuvPicture};
use std::ops::Range;

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub strength: f64,
    pub balance_strength: f64,
    pub contrast_strength: f64,
    pub color_strength: f64,
    pub black_percentile: f64,
    pub white_percentile: f64,
    pub target_black: f64,
    pub target_white: f64,
    pub target_chroma: f64,
    pub neutral_radius: f64,
    pub lighting_protection: f64,
    pub cut_threshold: f64,
    /// Time constant in seconds. Zero disables temporal blending.
    pub temporal_smoothing: f64,
    /// Fraction of measured within-shot balance drift to follow.
    pub drift_tracking: f64,
    pub workers: usize,
}

impl Settings {
    pub fn validate(&self) -> Result<()> {
        for (key, v) in [
            ("strength", self.strength),
            ("balance_strength", self.balance_strength),
            ("contrast_strength", self.contrast_strength),
            ("color_strength", self.color_strength),
            ("target_black", self.target_black),
            ("target_white", self.target_white),
            ("target_chroma", self.target_chroma),
            ("neutral_radius", self.neutral_radius),
            ("lighting_protection", self.lighting_protection),
            ("cut_threshold", self.cut_threshold),
            ("drift_tracking", self.drift_tracking),
        ] {
            if !(0.0..=1.0).contains(&v) {
                return Err(format!("{key} must be between 0 and 1"));
            }
        }
        if !(0.0 <= self.black_percentile
            && self.black_percentile < self.white_percentile
            && self.white_percentile <= 100.0)
        {
            return Err("Require 0 <= black_percentile < white_percentile <= 100".into());
        }
        if self.target_black >= self.target_white {
            return Err("target_black must be below target_white".into());
        }
        if !self.temporal_smoothing.is_finite() || self.temporal_smoothing < 0.0 {
            return Err("temporal_smoothing must be a nonnegative number of seconds".into());
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct Signal {
    width: usize,
    height: usize,
    depth: u8,
    chroma: ChromaSubsampling,
    black: f64,
    span: f64,
    center: f64,
    chroma_span: f64,
    max: f64,
}

impl Signal {
    fn new(frame: &YuvPicture) -> Self {
        let scale = f64::from(1u32 << (frame.bit_depth() - 8));
        let full = frame.color().full_range;
        let max = f64::from(frame.max_sample());
        Self {
            width: frame.width() as usize,
            height: frame.height() as usize,
            depth: frame.bit_depth(),
            chroma: frame.chroma(),
            black: if full { 0.0 } else { 16.0 * scale },
            span: if full { max } else { 219.0 * scale },
            center: 128.0 * scale,
            chroma_span: if full { max } else { 224.0 * scale },
            max,
        }
    }

    fn luma(self, code: u16) -> f64 {
        (f64::from(code) - self.black) / self.span
    }

    fn chroma_index(self, x: usize, y: usize) -> usize {
        match self.chroma {
            ChromaSubsampling::Yuv420 => y / 2 * self.width.div_ceil(2) + x / 2,
            ChromaSubsampling::Yuv422 => y * self.width.div_ceil(2) + x / 2,
            ChromaSubsampling::Yuv444 => y * self.width + x,
        }
    }
}

// Integral reductions keep percentiles, cut decisions and corrections identical
// across worker counts. Chroma moments use the original, unrounded code values.
#[derive(Clone, Copy, Default)]
struct Sums {
    count: u64,
    y: u128,
    u: i128,
    v: i128,
    energy: u128,
}

impl Sums {
    fn add(&mut self, y: u16, u: i64, v: i64, weight: u64) {
        self.count += weight;
        self.y += u128::from(y) * u128::from(weight);
        self.u += i128::from(u) * i128::from(weight);
        self.v += i128::from(v) * i128::from(weight);
        self.energy += (u * u + v * v) as u128 * u128::from(weight);
    }

    fn merge(&mut self, other: &Self) {
        self.count += other.count;
        self.y += other.y;
        self.u += other.u;
        self.v += other.v;
        self.energy += other.energy;
    }

    fn mean(&self, signal: Signal) -> [f64; 3] {
        let n = self.count.max(1) as f64;
        [
            (self.y as f64 / n - signal.black) / signal.span,
            self.u as f64 / n / signal.chroma_span,
            self.v as f64 / n / signal.chroma_span,
        ]
    }
}

struct Histogram {
    luma: Vec<u64>,
    total: Sums,
    neutrals: [Sums; 2],
    tiles: [Sums; 16],
}

impl Histogram {
    fn empty(signal: Signal) -> Self {
        Self {
            luma: vec![0; 1 << signal.depth],
            total: Sums::default(),
            neutrals: [Sums::default(); 2],
            tiles: [Sums::default(); 16],
        }
    }

    fn merge(&mut self, other: &Self) {
        for (out, value) in self.luma.iter_mut().zip(&other.luma) {
            *out += value;
        }
        self.total.merge(&other.total);
        for (out, value) in self.neutrals.iter_mut().zip(&other.neutrals) {
            out.merge(value);
        }
        for (out, value) in self.tiles.iter_mut().zip(&other.tiles) {
            out.merge(value);
        }
    }

    fn percentile(&self, percent: f64, signal: Signal) -> f64 {
        let rank = (self.total.count.saturating_sub(1) as f64 * percent / 100.0).round() as u64;
        let mut n = 0;
        for (code, frequency) in self.luma.iter().enumerate() {
            n += frequency;
            if n > rank {
                return signal.luma(code as u16).clamp(0.0, 1.0);
            }
        }
        0.0
    }

    fn measure(frame: &YuvPicture, pixels: Range<usize>, radius: f64) -> Self {
        let s = Signal::new(frame);
        let mut hist = Self::empty(s);
        let radius2 = (radius * s.chroma_span).powi(2);
        for i in pixels {
            if frame.alpha().is_some_and(|alpha| alpha[i] == 0) {
                continue;
            }
            let x = i % s.width;
            let y = i / s.width;
            let j = s.chroma_index(x, y);
            let code = frame.y()[i].min(s.max as u16);
            let u = i64::from(frame.cb()[j]) - s.center as i64;
            let v = i64::from(frame.cr()[j]) - s.center as i64;
            hist.luma[code as usize] += 1;
            hist.total.add(code, u, v, 1);
            hist.tiles[(y * 4 / s.height) * 4 + x * 4 / s.width].add(code, u, v, 1);
            // A smooth radial weight excludes strongly coloured objects. Split
            // the neutral axis to distinguish a pedestal cast from gain drift.
            let r2 = (u * u + v * v) as f64;
            let light = s.luma(code);
            if r2 < radius2 && light > 0.0 && light < 1.0 {
                let weight = ((1.0 - r2 / radius2).powi(2) * 65535.0).round() as u64;
                hist.neutrals[usize::from(light >= 0.5)].add(code, u, v, weight);
            }
        }
        hist
    }

    fn balance(&self, s: Signal) -> Balance {
        let mut combined = self.neutrals[0];
        combined.merge(&self.neutrals[1]);
        let [_, u, v] = combined.mean(s);
        let mut result = Balance::default();
        for (i, sums) in self.neutrals.iter().enumerate() {
            let [_, a, b] = sums.mean(s);
            result.axis[i] = if sums.count == 0 { [u, v] } else { [a, b] };
        }
        result.support = combined.count as f64 / (65535.0 * self.total.count.max(1) as f64);
        result
    }

    fn distance(&self, other: &Self, s: Signal) -> f64 {
        // Compare both location and distribution. Cumulative histogram
        // distances change continuously when a tone moves by one code.
        let mut spatial = 0.0;
        let mut weight = 0.0;
        for (a, b) in self.tiles.iter().zip(&other.tiles) {
            let [y, u, v] = a.mean(s);
            let [l, p, q] = b.mean(s);
            let n = a.count.min(b.count) as f64;
            spatial += n * (y - l).abs().hypot((u - p).hypot(v - q));
            weight += n;
        }
        let (mut a, mut b, mut area) = (0u64, 0u64, 0.0);
        for (left, right) in self.luma.iter().zip(&other.luma) {
            a += left;
            b += right;
            area += (a as f64 / self.total.count.max(1) as f64
                - b as f64 / other.total.count.max(1) as f64)
                .abs();
        }
        (spatial / weight.max(1.0)).max(area / s.span).min(1.0)
    }
}

#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct Balance {
    /// Cb and Cr deviation at the shadow and highlight neutral anchors.
    pub axis: [[f64; 2]; 2],
    pub support: f64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Shot {
    pub start: usize,
    pub end: usize,
    pub cut_score: f64,
    pub black: f64,
    pub white: f64,
    pub balance: Balance,
    pub chroma_rms: f64,
    pub fade: f64,
    pub confidence: f64,
    pub contrast: f64,
    pub chroma_gain: f64,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Correction {
    pub cast: [[f64; 2]; 2],
    // Displacements of the two luma anchors, not the sample values.
    pub shadows: f64,
    pub highlights: f64,
    pub chroma_boost: f64,
}

impl Correction {
    fn blend(mut self, other: Self, weight: f64) -> Self {
        let mix = |a: f64, b: f64| a + weight * (b - a);
        for i in 0..2 {
            for c in 0..2 {
                self.cast[i][c] = mix(self.cast[i][c], other.cast[i][c]);
            }
        }
        self.shadows = mix(self.shadows, other.shadows);
        self.highlights = mix(self.highlights, other.highlights);
        self.chroma_boost = mix(self.chroma_boost, other.chroma_boost);
        self
    }
}

struct Measurement {
    seconds: f64,
    balance: Balance,
    monochrome: bool,
}

pub struct Analysis {
    settings: Settings,
    signal: Signal,
    current: Histogram,
    previous: Option<Histogram>,
    shots: Vec<Shot>,
    frames: Vec<Measurement>,
    start: usize,
    cut_score: f64,
    pub threads: usize,
}

pub struct Plan {
    pub shots: Vec<Shot>,
    pub corrections: Vec<Correction>,
    pub threads: usize,
    signal: Signal,
    settings: Settings,
}

fn partitions(len: usize, workers: usize) -> Vec<Range<usize>> {
    // One task per available slot. Empty partitions have no pixels to process.
    let tasks = workers.min(len);
    (0..tasks)
        .map(|i| {
            let boundary = |j| (j as u128 * len as u128 / tasks as u128) as usize;
            boundary(i)..boundary(i + 1)
        })
        .collect()
}

impl Settings {
    pub fn worker_count(&self, topology: &ComputeTopology) -> usize {
        if self.workers == 0 {
            topology.cpu_cores.max(1)
        } else {
            self.workers
        }
    }

    pub fn histogram_bytes(&self, topology: &ComputeTopology, depth: u8, pixels: usize) -> u64 {
        let each = (1u64 << depth) * 8 + std::mem::size_of::<Histogram>() as u64;
        (self.worker_count(topology).min(pixels) as u64 + 3).saturating_mul(each)
    }
}

impl Analysis {
    pub fn new(settings: Settings, first: &YuvPicture) -> Result<Self> {
        settings.validate()?;
        let signal = Signal::new(first);
        Ok(Self {
            settings,
            signal,
            current: Histogram::empty(signal),
            previous: None,
            shots: Vec::new(),
            frames: Vec::new(),
            start: 0,
            cut_score: 0.0,
            threads: 0,
        })
    }

    pub fn push(
        &mut self,
        frame: &YuvPicture,
        seconds: f64,
        topology: &ComputeTopology,
    ) -> Result<()> {
        if Signal::new(frame) != self.signal {
            return Err("Source picture format changed".into());
        }
        if !seconds.is_finite()
            || seconds < 0.0
            || self.frames.last().is_some_and(|f| f.seconds >= seconds)
        {
            return Err("Source presentation times must increase".into());
        }
        let cfg = self.settings;
        let workers = cfg.worker_count(topology);
        let (parts, receipt) = parallel_map_workers(
            topology,
            "color analysis",
            workers,
            cfg.workers != 0,
            &partitions(frame.y().len(), workers),
            |range| Histogram::measure(frame, range.clone(), cfg.neutral_radius),
        );
        self.threads = self.threads.max(receipt.threads);
        let mut parts = parts.into_iter();
        let mut histogram = parts.next().ok_or("Source has no pixels")?;
        for part in parts {
            histogram.merge(&part);
        }
        if let Some(prev) = &self.previous {
            let score = histogram.distance(prev, self.signal);
            if score > cfg.cut_threshold {
                self.close_shot();
                self.current = Histogram::empty(self.signal);
                self.start = self.frames.len();
                self.cut_score = score;
            }
        }
        self.frames.push(Measurement {
            seconds,
            balance: histogram.balance(self.signal),
            monochrome: histogram.total.energy == 0,
        });
        self.current.merge(&histogram);
        self.previous = Some(histogram);
        Ok(())
    }

    fn close_shot(&mut self) {
        let h = &self.current;
        let s = self.signal;
        let cfg = self.settings;
        let black = h.percentile(cfg.black_percentile, s);
        let white = h.percentile(cfg.white_percentile, s);
        let balance = h.balance(s);
        let [_, u, v] = h.total.mean(s);
        let energy = h.total.energy as f64 / h.total.count.max(1) as f64 / s.chroma_span.powi(2);
        // Remove the cast before judging how much colour remains.
        let chroma_rms = (energy - u * u - v * v).max(0.0).sqrt();
        let relative = if cfg.target_chroma > 0.0 {
            (chroma_rms / cfg.target_chroma).min(1.0)
        } else {
            1.0
        };
        let fade = 1.0 - relative;
        let span = white - black;
        // Lack of tonal coverage and neutral support are evidence against
        // interpreting scene illumination as tape damage. A flat field has
        // no reliable anchors even with protection disabled.
        let trust = balance.support.sqrt() * (span * (1.0 + span)).min(1.0);
        let confidence = if span > 0.0 {
            1.0 - cfg.lighting_protection * (1.0 - trust)
        } else {
            0.0
        };
        // A one-sided histogram is often a night scene or backlighting.
        let low = (black - cfg.target_black).max(0.0);
        let high = (cfg.target_white - white).max(0.0);
        let symmetry = if low + high > 0.0 {
            2.0 * low.min(high) / (low + high)
        } else {
            0.0
        };
        let confidence_mix = cfg.strength * confidence;
        let contrast = confidence_mix
            * cfg.contrast_strength
            * (1.0 - cfg.lighting_protection * (1.0 - symmetry));
        // The gain tapers back to unity at the noise floor and at the
        // desired colour spread. Exact monochrome stays monochrome.
        let chroma_gain =
            1.0 + confidence_mix * cfg.color_strength * fade * (4.0 * relative * fade);
        self.shots.push(Shot {
            start: self.start,
            end: self.frames.len(),
            cut_score: self.cut_score,
            black,
            white,
            balance,
            chroma_rms,
            fade,
            confidence,
            contrast,
            chroma_gain,
        });
    }

    pub fn finish(mut self) -> Result<Plan> {
        if self.frames.is_empty() {
            return Err("No video frames".into());
        }
        self.close_shot();
        let cfg = self.settings;
        let mut corrections = Vec::with_capacity(self.frames.len());
        let mut links = vec![0.0; self.frames.len()];
        let mut previous: Option<&Shot> = None;
        for shot in &self.shots {
            for i in shot.start..shot.end {
                let frame = self.frames[i].balance;
                let mut cast = shot.balance.axis;
                for (band, channels) in cast.iter_mut().enumerate() {
                    for (c, v) in channels.iter_mut().enumerate() {
                        *v += cfg.drift_tracking * frame.support * (frame.axis[band][c] - *v);
                        *v *= cfg.strength * cfg.balance_strength * shot.confidence;
                    }
                }
                corrections.push(Correction {
                    cast,
                    shadows: shot.contrast * (shot.black - cfg.target_black).max(0.0),
                    highlights: shot.contrast * (cfg.target_white - shot.white).max(0.0),
                    chroma_boost: shot.chroma_gain - 1.0,
                });
                if i != 0 && cfg.temporal_smoothing > 0.0 {
                    let elapsed = self.frames[i].seconds - self.frames[i - 1].seconds;
                    let decay = (-elapsed / cfg.temporal_smoothing).exp();
                    links[i] = if i == shot.start {
                        let prior = previous.unwrap();
                        // Uncertain or differently lit shots break the filter.
                        let mut delta: f64 = 0.0;
                        for b in 0..2 {
                            let [u, v] = shot.balance.axis[b];
                            let [a, d] = prior.balance.axis[b];
                            delta = delta.max((u - a).hypot(v - d));
                        }
                        let similarity =
                            (1.0 - delta / cfg.neutral_radius.max(f64::EPSILON)).max(0.0);
                        decay * similarity * prior.confidence.min(shot.confidence)
                    } else {
                        decay
                    };
                }
            }
            previous = Some(shot);
        }
        // Zero-phase exponential smoothing on presentation time. Each pass
        // uses the untouched estimates, avoiding a directional edit bias.
        let mut reverse = corrections.clone();
        for i in 1..corrections.len() {
            corrections[i] = corrections[i].blend(corrections[i - 1], links[i]);
        }
        for i in (1..reverse.len()).rev() {
            reverse[i - 1] = reverse[i - 1].blend(reverse[i], links[i]);
        }
        for ((out, back), frame) in corrections.iter_mut().zip(reverse).zip(&self.frames) {
            *out = out.blend(back, 0.5);
            // A grayscale insert can have excellent neutral support. Neither
            // a shared shot estimate nor a neighboring cast may tint it.
            if frame.monochrome {
                out.cast = [[0.0; 2]; 2];
                out.chroma_boost = 0.0;
            }
        }
        Ok(Plan {
            signal: self.signal,
            settings: cfg,
            shots: self.shots,
            corrections,
            threads: self.threads,
        })
    }
}

impl Plan {
    pub fn restore(
        &self,
        index: usize,
        frame: &YuvPicture,
        topology: &ComputeTopology,
    ) -> Result<YuvPicture> {
        let correction = *self
            .corrections
            .get(index)
            .ok_or("No correction for this frame")?;
        let s = self.signal;
        if Signal::new(frame) != s {
            return Err("Source picture format changed between passes".into());
        }
        if correction == Correction::default() {
            return Ok(frame.clone());
        }
        let shot = &self.shots[self.shots.partition_point(|shot| shot.end <= index)];
        let workers = self.settings.worker_count(topology);
        let ranges = partitions(frame.y().len(), workers);
        let (cw, _) = frame.chroma_dimensions();
        let (sx, sy) = match s.chroma {
            ChromaSubsampling::Yuv420 => (2, 2),
            ChromaSubsampling::Yuv422 => (2, 1),
            ChromaSubsampling::Yuv444 => (1, 1),
        };
        let (parts, _) = parallel_map_workers(
            topology,
            "color restoration",
            workers,
            self.settings.workers != 0,
            &ranges,
            |range| {
                // Continue the curve to the signal endpoints. Values in the
                // footroom and headroom are retained, not clipped to legal range.
                let low = correction
                    .shadows
                    .min((shot.black - self.settings.target_black).max(0.0));
                let high = correction
                    .highlights
                    .min((self.settings.target_white - shot.white).max(0.0));
                let mut luma = Vec::with_capacity(range.len());
                for &code in &frame.y()[range.clone()] {
                    let y = s.luma(code);
                    let delta = if y <= 0.0 || y >= 1.0 || shot.white <= shot.black {
                        0.0
                    } else if y < shot.black {
                        -low * y / shot.black
                    } else if y > shot.white {
                        high * (1.0 - y) / (1.0 - shot.white)
                    } else {
                        (low + high) * (y - shot.black) / (shot.white - shot.black) - low
                    };
                    luma.push((f64::from(code) + delta * s.span).round().clamp(0.0, s.max) as u16);
                }
                let boundary =
                    |i| (i as u128 * frame.cb().len() as u128 / frame.y().len() as u128) as usize;
                let chroma = boundary(range.start)..boundary(range.end);
                let mut cb = Vec::with_capacity(chroma.len());
                let mut cr = Vec::with_capacity(chroma.len());
                for j in chroma {
                    let x = j % cw as usize * sx;
                    let y = j / cw as usize * sy;
                    let mut level = 0.0;
                    let mut count = 0;
                    for row in y..(y + sy).min(s.height) {
                        for col in x..(x + sx).min(s.width) {
                            level += s.luma(frame.y()[row * s.width + col]);
                            count += 1;
                        }
                    }
                    let t = ((level / count as f64 - shot.black)
                        / (shot.white - shot.black).max(f64::EPSILON))
                    .clamp(0.0, 1.0);
                    let balance = |c: usize, code: u16| {
                        let cast = correction.cast[0][c] * (1.0 - t) + correction.cast[1][c] * t;
                        (f64::from(code) - s.center) / s.chroma_span - cast
                    };
                    let u = balance(0, frame.cb()[j]);
                    let v = balance(1, frame.cr()[j]);
                    // Taper the boost at the boundary with one factor for both
                    // components so saturated detail keeps its hue.
                    let room = (1.0 - 2.0 * u.abs().max(v.abs())).max(0.0);
                    let gain = 1.0 + correction.chroma_boost * room;
                    let sample = |value: f64| {
                        (s.center + value * gain * s.chroma_span)
                            .round()
                            .clamp(0.0, s.max) as u16
                    };
                    cb.push(sample(u));
                    cr.push(sample(v));
                }
                (luma, cb, cr)
            },
        );
        let mut y = Vec::with_capacity(frame.y().len());
        let mut cb = Vec::with_capacity(frame.cb().len());
        let mut cr = Vec::with_capacity(frame.cr().len());
        for (l, u, v) in parts {
            y.extend(l);
            cb.extend(u);
            cr.extend(v);
        }
        YuvPicture::new(
            frame.width(),
            frame.height(),
            s.depth,
            s.chroma,
            frame.color(),
            y,
            cb,
            cr,
            frame.alpha().map(<[u16]>::to_vec),
        )
        .map_err(|e| e.to_string())
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            strength: 1.0,
            balance_strength: 1.0,
            contrast_strength: 1.0,
            color_strength: 1.0,
            black_percentile: 1.0,
            white_percentile: 99.0,
            target_black: 0.02,
            target_white: 0.98,
            target_chroma: 0.09,
            neutral_radius: 0.085,
            lighting_protection: 1.0,
            cut_threshold: 0.22,
            temporal_smoothing: 0.4,
            drift_tracking: 0.5,
            workers: 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::active_topology;
    use crate::time_remap::ColorMetadata;

    fn bars(cast: i32, reverse: bool) -> YuvPicture {
        let mut y: Vec<u16> = (0..1024).map(|i| 48 + (i % 32) * 5).collect();
        if reverse {
            y.reverse();
        }
        let cb = (0..256)
            .map(|i| {
                (128 + cast
                    + match i % 4 {
                        0 => -10,
                        3 => 10,
                        _ => 0,
                    }) as u16
            })
            .collect();
        YuvPicture::new(
            32,
            32,
            8,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt601(),
            y,
            cb,
            vec![(128 - cast) as u16; 256],
            None,
        )
        .unwrap()
    }

    fn plan(settings: Settings, frames: &[YuvPicture]) -> Plan {
        let mut a = Analysis::new(settings, &frames[0]).unwrap();
        let topology = active_topology(false);
        for (i, frame) in frames.iter().enumerate() {
            a.push(frame, i as f64 / 25.0, &topology).unwrap();
        }
        a.finish().unwrap()
    }

    #[test]
    fn percentiles_ignore_impulses_and_strength_controls_the_actual_signal() {
        let mut frame = bars(5, false);
        let mut y = frame.y().to_vec();
        y[50] = 16;
        y[77] = 235;
        frame = YuvPicture::new(
            32,
            32,
            8,
            frame.chroma(),
            frame.color(),
            y,
            frame.cb().to_vec(),
            frame.cr().to_vec(),
            None,
        )
        .unwrap();
        let topology = active_topology(false);
        let mut settings = Settings::default();
        let mut previous = 49;
        for strength in [0.0, 0.5, 1.0] {
            settings.strength = strength;
            let p = plan(settings, std::slice::from_ref(&frame));
            assert_eq!(p.shots[0].black, 32.0 / 219.0);
            let out = p.restore(0, &frame, &topology).unwrap();
            assert!(out.y()[0] < previous);
            previous = out.y()[0];
            if strength == 0.0 {
                assert_eq!(out, frame);
            } else {
                assert!(out.cr()[0] > 123);
                assert!(out.cb()[3] - out.cb()[0] > 20);
                assert_eq!(out.y()[50], 16);
                assert_eq!(out.y()[77], 235);
            }
        }
        settings.black_percentile = 0.0;
        settings.white_percentile = 100.0;
        let p = plan(settings, &[frame]);
        assert_eq!((p.shots[0].black, p.shots[0].white), (0.0, 1.0));
    }

    #[test]
    fn smoothing_is_bidirectional_across_cuts_and_tracks_drift_inside_shots() {
        let frames = [bars(2, false), bars(4, false), bars(7, true), bars(8, true)];
        let smooth = plan(Settings::default(), &frames);
        let raw = plan(
            Settings {
                temporal_smoothing: 0.0,
                ..Default::default()
            },
            &frames,
        );
        assert_eq!(smooth.shots.len(), 2);
        assert_eq!(smooth.shots[1].start, 2);
        let step = |p: &Plan| p.corrections[2].cast[0][0] - p.corrections[1].cast[0][0];
        assert!(step(&smooth).abs() < step(&raw).abs());
        assert_ne!(raw.corrections[0].cast, raw.corrections[1].cast);
        let fixed = plan(
            Settings {
                drift_tracking: 0.0,
                temporal_smoothing: 0.0,
                ..Default::default()
            },
            &frames,
        );
        assert_eq!(fixed.corrections[0], fixed.corrections[1]);
        assert_ne!(fixed.corrections[1], fixed.corrections[2]);
    }

    #[test]
    fn lighting_and_monochrome_do_not_inherit_neighboring_casts() {
        let frames = [bars(6, false), bars(38, true), bars(-4, false)];
        let p = plan(Settings::default(), &frames);
        assert_eq!(p.shots.len(), 3);
        assert_eq!(p.shots[1].confidence, 0.0);
        assert_eq!(
            p.restore(1, &frames[1], &active_topology(false)).unwrap(),
            frames[1]
        );
        let frame = YuvPicture::new(
            32,
            32,
            8,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt709(),
            vec![140; 1024],
            vec![128; 256],
            vec![128; 256],
            None,
        )
        .unwrap();
        let p = plan(Settings::default(), &[frame]);
        assert_eq!(p.corrections[0], Correction::default());
    }

    #[test]
    fn grayscale_insert_keeps_neutral_chroma_across_and_within_shots() {
        let gray = YuvPicture::new(
            32,
            32,
            8,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt601(),
            bars(0, true).y().to_vec(),
            vec![128; 256],
            vec![128; 256],
            None,
        )
        .unwrap();
        let frames = [bars(6, false), gray, bars(6, false)];
        for (cut_threshold, count) in [(0.22, 3), (1.0, 1)] {
            let p = plan(
                Settings {
                    cut_threshold,
                    ..Default::default()
                },
                &frames,
            );
            assert_eq!(p.shots.len(), count);
            let out = p.restore(1, &frames[1], &active_topology(false)).unwrap();
            assert_eq!(out.cb(), frames[1].cb());
            assert_eq!(out.cr(), frames[1].cr());
            assert!(out.y()[0] > frames[1].y()[0]);
        }
    }

    #[test]
    fn signal_precision_alpha_and_explicit_workers_survive_both_passes() {
        let mut topo = active_topology(false);
        topo.cpu_cores = 2;
        let alpha: Vec<u16> = (0..1024).collect();
        let frame = YuvPicture::new(
            32,
            32,
            10,
            ChromaSubsampling::Yuv444,
            ColorMetadata {
                full_range: true,
                ..ColorMetadata::bt709()
            },
            (0..1024).map(|i| 110 + i % 801).collect(),
            vec![529; 1024],
            vec![498; 1024],
            Some(alpha),
        )
        .unwrap();
        let run = |workers| {
            let settings = Settings {
                workers,
                ..Default::default()
            };
            let mut a = Analysis::new(settings, &frame).unwrap();
            a.push(&frame, 0.0, &topo).unwrap();
            assert_eq!(a.threads, if workers == 0 { 2 } else { workers });
            let p = a.finish().unwrap();
            let pic = p.restore(0, &frame, &topo).unwrap();
            assert_eq!(pic.alpha(), frame.alpha());
            assert_eq!(pic.bit_depth(), 10);
            assert_eq!(pic.chroma(), frame.chroma());
            assert!(pic.y().iter().any(|v| *v > 255 && *v % 4 != 0));
            (p.shots, pic)
        };
        assert_eq!(run(0), run(1));
        assert_eq!(run(1), run(7));
    }
}
