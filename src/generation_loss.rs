//! Read-only compression history analysis. Decoding stays in reference order,
//! measurement and shot boundaries in presentation order. Only the previous
//! luma plane, a reorder queue and per-shot statistics survive a frame.
mod metrics;
mod source;

use crate::media_pipeline::{compute::ComputeTopology, h264::AvcCodingStats, types::MemoryPolicy};
use crate::memory_budget::{self, AccountedVec};
use metrics::{Footprint, Picture, Spatial};
use std::collections::BTreeMap;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

type Result<T> = std::result::Result<T, String>;

#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub frame_start: usize,
    /// Zero extends through the last displayed picture.
    pub frame_count: usize,
    pub sensitivity: f64,
    pub cut_threshold: f64,
    pub min_repetitions: usize,
    pub workers: usize,
    pub yolo: bool,
}

impl Options {
    pub fn validate(&self) -> Result<()> {
        for (name, value) in [
            ("sensitivity", self.sensitivity),
            ("cut_threshold", self.cut_threshold),
        ] {
            if !(0.0..=100.0).contains(&value) {
                return Err(format!("{name} must be between 0 and 100"));
            }
        }
        if self.min_repetitions < 3 {
            return Err("min_repetitions needs at least three peaks to establish a period".into());
        }
        Ok(())
    }

    fn end(&self) -> usize {
        if self.frame_count == 0 {
            usize::MAX
        } else {
            self.frame_start.saturating_add(self.frame_count)
        }
    }
}

#[derive(Debug)]
pub struct Report {
    pub codec: &'static str,
    pub quantizer_unit: &'static str,
    pub clock: &'static str,
    pub timescale: u32,
    pub workers: usize,
    pub yolo: bool,
    pub shots: Vec<Shot>,
}

#[derive(Debug)]
pub struct Shot {
    pub start_frame: usize,
    pub end_frame: usize,
    pub start_tick: u64,
    pub end_tick: u64,
    pub width: usize,
    pub height: usize,
    pub bit_depth: u8,
    pub keyframes: Vec<usize>,
    pub b_frames: usize,
    pub coded_bytes: u64,
    pub quantizers: BTreeMap<i16, u64>,
    pub mean_quantizer: Option<f64>,
    pub quantizer_deviation: Option<f64>,
    pub coded_ac_samples: u64,
    pub coded_comb: f64,
    pub coded_period: Option<usize>,
    pub decoded_ac_samples: u64,
    pub decoded_comb: f64,
    pub decoded_period: Option<usize>,
    pub prediction_period: Option<usize>,
    pub prediction_score: f64,
    pub block_excess: [f64; 3],
    pub ringing: f64,
    pub severity: f64,
    pub double_compression_score: f64,
    pub suspected_double_compression: bool,
    pub affected: bool,
    pub deblock_percent: u8,
    pub dering_percent: u8,
}

#[derive(Default)]
struct Coding {
    key: bool,
    bytes: u64,
    quantizers: BTreeMap<i16, u64>,
    stats: AvcCodingStats,
}

struct Stamp {
    start: u64,
    end: u64,
}

pub fn check_cancel(stop: &AtomicBool) -> Result<()> {
    if stop.load(Ordering::Acquire) || disc_os_ffi::fs::shutdown_requested() {
        Err("Generation loss analysis cancelled".into())
    } else {
        Ok(())
    }
}

struct Segment {
    start: usize,
    ticks: Stamp,
    geometry: (usize, usize, u8),
    footprint: AccountedVec<Footprint>,
    bytes: u64,
    quantizers: BTreeMap<i16, u64>,
    ac: BTreeMap<(u8, bool, bool), [u64; 64]>,
    decoded: [u64; 64],
    block: [f64; 3],
    interior: f64,
    ring: f64,
}

impl Segment {
    fn new(start: usize, tick: u64, p: &Picture, yolo: bool) -> Self {
        Self {
            start,
            ticks: Stamp {
                start: tick,
                end: tick,
            },
            geometry: p.geometry(),
            footprint: AccountedVec::new("prediction footprint", yolo),
            bytes: 0,
            quantizers: BTreeMap::new(),
            ac: BTreeMap::new(),
            decoded: [0; 64],
            block: [0.0; 3],
            interior: 0.0,
            ring: 0.0,
        }
    }

    fn add(&mut self, coding: Coding, spatial: &Spatial, until: u64) -> Result<()> {
        let stats = coding.stats;
        let blocks = stats.blocks.max(1) as f64;
        let first = self.footprint.is_empty();
        self.footprint.push(Footprint {
            key: coding.key,
            b: stats.bidirectional,
            bytes: coding.bytes as f64,
            activity: (stats.intra as f64 - stats.skipped as f64 + stats.residual_blocks as f64)
                / blocks,
            change: if first { 0.0 } else { spatial.mad },
            motion: stats.motion_quarters as f64 / (64.0 * blocks),
        })?;
        self.ticks.end = until;
        self.bytes += coding.bytes;
        for (qp, n) in coding.quantizers {
            *self.quantizers.entry(qp).or_default() += n;
        }
        for (class, hist) in stats.ac {
            let total = self.ac.entry(class).or_insert([0; 64]);
            for (sum, n) in total.iter_mut().zip(hist) {
                *sum += n;
            }
        }
        for (sum, n) in self.decoded.iter_mut().zip(spatial.ac) {
            *sum += n;
        }
        for (sum, x) in self.block.iter_mut().zip(spatial.excess) {
            *sum += x;
        }
        self.interior += spatial.interior;
        self.ring += spatial.ring;
        Ok(())
    }

    fn finish(self, options: &Options, stop: &AtomicBool) -> Result<Shot> {
        let frames = self.footprint.as_slice();
        let count = frames.len() as f64;
        let keyframes = frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.key)
            .map(|(i, _)| self.start + i)
            .collect();
        let (prediction_score, prediction_period) =
            metrics::cadence(frames, options.min_repetitions, stop)?;
        let (decoded_comb, decoded_period) = metrics::comb(&self.decoded);
        let mut coded_ac_samples = 0;
        let mut coded_comb = 0.0;
        let mut coded_period = None;
        for hist in self.ac.values() {
            let n = hist[1..].iter().sum::<u64>();
            coded_ac_samples += n;
            let (score, period) = metrics::comb(hist);
            if score > coded_comb {
                coded_comb = score;
                coded_period = period;
            }
        }
        let observations = self.quantizers.values().sum::<u64>();
        let mean_quantizer = (observations > 0).then(|| {
            self.quantizers
                .iter()
                .map(|(&q, &n)| f64::from(q) * n as f64)
                .sum::<f64>()
                / observations as f64
        });
        let quantizer_deviation = mean_quantizer.map(|avg| {
            (self
                .quantizers
                .iter()
                .map(|(&q, &n)| (f64::from(q) - avg).powi(2) * n as f64)
                .sum::<f64>()
                / observations as f64)
                .sqrt()
        });
        let block_excess = self.block.map(|x| x / count);
        let ringing = self.ring / count;
        let peak = block_excess.into_iter().fold(0.0, f64::max);
        // Normalise blocking by local texture and ringing by luma levels.
        // These are severity indices, not an estimate of lost source PSNR.
        let blocking = peak / (peak + 2.0 + self.interior / count * 0.5);
        let ripple = ringing / (ringing + 2.0);
        let damage = 1.0 - (1.0 - blocking) * (1.0 - ripple);
        // An isolated high QP or a current GOP cadence never implies a
        // second pass. Only a repeated quantizer peak or an off-GOP
        // prediction footprint can carry that inference.
        let spectral = (coded_comb * 2.5).min(1.0);
        let temporal = (prediction_score * 1.6).min(1.0);
        let corroboration = (decoded_comb + damage).min(1.0);
        let double_compression_score =
            100.0 * (1.0 - (1.0 - spectral) * (1.0 - temporal)) * (0.85 + 0.15 * corroboration);
        let severity = damage * 100.0;
        let suspected_double_compression =
            double_compression_score >= 85.0 - 0.7 * options.sensitivity;
        let affected =
            suspected_double_compression || severity >= 65.0 - 0.55 * options.sensitivity;
        let strength = |x: f64| {
            if affected {
                (100.0 * x).round() as u8
            } else {
                0
            }
        };
        Ok(Shot {
            start_frame: self.start,
            end_frame: self.start + frames.len(),
            start_tick: self.ticks.start,
            end_tick: self.ticks.end,
            width: self.geometry.0,
            height: self.geometry.1,
            bit_depth: self.geometry.2,
            keyframes,
            b_frames: frames.iter().filter(|f| f.b).count(),
            coded_bytes: self.bytes,
            quantizers: self.quantizers,
            mean_quantizer,
            quantizer_deviation,
            coded_ac_samples,
            coded_comb,
            coded_period,
            decoded_comb,
            decoded_period,
            decoded_ac_samples: self.decoded[1..].iter().sum(),
            prediction_score,
            prediction_period,
            block_excess,
            ringing,
            severity,
            double_compression_score,
            suspected_double_compression,
            affected,
            deblock_percent: strength(blocking),
            dering_percent: strength(ripple),
        })
    }
}

struct Analysis<'a> {
    options: Options,
    topology: ComputeTopology,
    stop: &'a AtomicBool,
    progress: &'a AtomicUsize,
    previous: Option<Picture>,
    histogram: [u64; 64],
    current: Option<Segment>,
    report: Report,
}

impl Analysis<'_> {
    fn close_shot(&mut self) -> Result<()> {
        if let Some(s) = self.current.take() {
            self.report
                .shots
                .try_reserve(1)
                .map_err(|_| "Cannot allocate shot report")?;
            self.report.shots.push(s.finish(&self.options, self.stop)?);
        }
        Ok(())
    }

    fn frame(&mut self, index: usize, time: Stamp, picture: Picture, coding: Coding) -> Result<()> {
        check_cancel(self.stop)?;
        let last = self
            .previous
            .as_ref()
            .filter(|p| p.geometry() == picture.geometry());
        let spatial = metrics::measure(
            &picture,
            last,
            &self.topology,
            self.options.workers,
            self.stop,
        )?;
        self.report.workers = self.report.workers.max(spatial.workers);
        let area = (picture.width * picture.height) as f64;
        let histogram_change = self
            .histogram
            .iter()
            .zip(spatial.luma)
            .map(|(&a, b)| a.abs_diff(b))
            .sum::<u64>() as f64
            / (2.0 * area);
        // Requiring spatial change as well prevents a tiny brightness shift
        // that crosses a histogram bin from becoming a hard cut.
        let change = 100.0 * (histogram_change * spatial.mad / 255.0).sqrt();
        if last.is_none() || (change > 0.0 && change >= self.options.cut_threshold) {
            self.close_shot()?;
            self.current = Some(Segment::new(index, time.start, &picture, self.report.yolo));
        }
        self.current
            .as_mut()
            .ok_or("Missing shot boundary")?
            .add(coding, &spatial, time.end)?;
        self.histogram = spatial.luma;
        self.previous = Some(picture);
        self.progress.fetch_add(1, Ordering::Relaxed);
        Ok(())
    }
}

pub fn analyze(
    path: &Path,
    options: Options,
    stop: &AtomicBool,
    progress: &AtomicUsize,
) -> Result<Report> {
    check_cancel(stop)?;
    options.validate()?;
    if !path.is_file() {
        return Err(format!(
            "Missing or invalid video source: {}",
            path.display()
        ));
    }
    let policy = memory_budget::shared_system_policy();
    let yolo = options.yolo || policy.mode.is_yolo();
    let mode = if yolo {
        MemoryPolicy::Yolo
    } else {
        crate::media_pipeline::active_memory_policy()
    };
    let topology = ComputeTopology::discover_with_memory(
        policy.capacity.system_total,
        Some(policy.system_ceiling()),
        mode,
        false,
    );
    let mut analysis = Analysis {
        options,
        topology,
        stop,
        progress,
        previous: None,
        histogram: [0; 64],
        current: None,
        report: Report {
            codec: "",
            quantizer_unit: "",
            clock: "",
            timescale: 0,
            workers: 0,
            yolo,
            shots: Vec::new(),
        },
    };
    source::read(path, &mut analysis)?;
    analysis.close_shot()?;
    check_cancel(stop)?;
    if analysis.report.shots.is_empty() {
        return Err("No displayed pictures in analysis range. Check frame_start and source".into());
    }
    Ok(analysis.report)
}

#[cfg(test)]
mod tests;
