//! Spatial evidence is accumulated in integers in native sample units. Only
//! the final ratios and the independent DCT histograms use a common 8-bit scale.
use super::{check_cancel, Result};
use crate::media_pipeline::compute::{parallel_map_workers, ComputeTopology};
use crate::memory_budget::BudgetLease;
use std::sync::atomic::AtomicBool;

pub(super) struct Picture {
    pub width: usize,
    pub height: usize,
    pub depth: u8,
    pub luma: Plane,
    _lease: BudgetLease,
}

pub(super) enum Plane {
    Byte(Vec<u8>),
    Wide(Vec<u16>),
}

impl Picture {
    pub fn new(width: usize, height: usize, depth: u8, luma: Plane, yolo: bool) -> Result<Self> {
        let (len, bytes) = match &luma {
            Plane::Byte(y) => (y.len(), y.capacity()),
            Plane::Wide(y) => (y.len(), y.capacity() * 2),
        };
        if width == 0
            || height == 0
            || width.checked_mul(height) != Some(len)
            || !(8..=16).contains(&depth)
        {
            return Err("Invalid decoded luma dimensions or precision".into());
        }
        Ok(Self {
            width,
            height,
            depth,
            luma,
            _lease: BudgetLease::reserve("generation luma", bytes as u64, yolo)?,
        })
    }

    pub fn geometry(&self) -> (usize, usize, u8) {
        (self.width, self.height, self.depth)
    }

    #[inline]
    fn pixel(&self, i: usize) -> i32 {
        match &self.luma {
            Plane::Byte(y) => i32::from(y[i]),
            Plane::Wide(y) => i32::from(y[i]),
        }
    }
}

#[derive(Clone)]
struct Region {
    bins: [u64; 64],
    ac: [u64; 64],
    difference: u64,
    edges: [u64; 8],
    pairs: [u64; 8],
    ringing: u64,
    strong: u64,
}

impl Region {
    fn empty() -> Self {
        Self {
            bins: [0; 64],
            ac: [0; 64],
            difference: 0,
            edges: [0; 8],
            pairs: [0; 8],
            ringing: 0,
            strong: 0,
        }
    }

    fn add(&mut self, other: Self) {
        self.difference += other.difference;
        self.ringing += other.ringing;
        self.strong += other.strong;
        for i in 0..8 {
            self.edges[i] += other.edges[i];
            self.pairs[i] += other.pairs[i];
        }
        for i in 0..64 {
            self.bins[i] += other.bins[i];
            self.ac[i] += other.ac[i];
        }
    }

    #[inline]
    fn edge(&mut self, p: &Picture, i: usize, step: usize, x: usize, end: usize) {
        let delta = p.pixel(i) - p.pixel(i - step);
        let energy = u64::from(delta.unsigned_abs());
        // Separate nested grids. A single very strong object edge should
        // not dominate many weak block discontinuities.
        let phase = 4 * usize::from(step != 1)
            + match x % 16 {
                0 => 3,
                8 => 2,
                4 | 12 => 1,
                _ => 0,
            };
        let unit = 1u64 << (p.depth - 8);
        self.edges[phase] += energy.min(32 * unit);
        self.pairs[phase] += 1;
        if energy >= 24 * unit && x >= 3 && x + 2 < end {
            // Overshoot and recovery on the same side of an edge. Count
            // only ripples weaker than the edge that excites them.
            self.strong += 1;
            for (a, b, c) in [
                (i, i + step, i + 2 * step),
                (i - step, i - 2 * step, i - 3 * step),
            ] {
                let slope = p.pixel(b) - p.pixel(a);
                let rebound = p.pixel(c) - p.pixel(b);
                let amplitude = u64::from(slope.unsigned_abs().min(rebound.unsigned_abs()));
                if slope.signum() == -rebound.signum() && amplitude * 3 < energy {
                    self.ringing += amplitude;
                }
            }
        }
    }

    // First horizontal and vertical AC terms of an orthonormal 8x8 DCT.
    // Pairwise antisymmetry cancels DC before the fixed-point multiply.
    fn dct(&mut self, p: &Picture, i: usize) {
        const COS: [i64; 4] = [16069, 13623, 9102, 3196];
        for (step, across) in [(1, p.width), (p.width, 1)] {
            let mut sum = 0i64;
            for (j, cos) in COS.iter().enumerate() {
                let mut diff = 0;
                for k in 0..8 {
                    let base = i + k * across;
                    diff += p.pixel(base + j * step) - p.pixel(base + (7 - j) * step);
                }
                sum += i64::from(diff) * cos;
            }
            let value = (sum.unsigned_abs() as f64
                / (16384.0 * 32f64.sqrt() * (1u64 << (p.depth - 8)) as f64))
                .round() as usize;
            if let Some(n) = self.ac.get_mut(value) {
                *n += 1;
            }
        }
    }
}

pub(super) struct Spatial {
    pub luma: [u64; 64],
    pub ac: [u64; 64],
    pub mad: f64,
    pub excess: [f64; 3],
    pub interior: f64,
    pub ring: f64,
    pub workers: usize,
}

pub(super) fn measure(
    p: &Picture,
    prev: Option<&Picture>,
    topology: &ComputeTopology,
    workers: usize,
    stop: &AtomicBool,
) -> Result<Spatial> {
    let area = p.width * p.height;
    let target = if workers == 0 {
        topology.cpu_cores
    } else {
        workers
    };
    // Divide by pixel count, not by rows or frame count. A small picture can
    // still use a wide CPU. A DCT tile belongs to the job owning its origin.
    let jobs = area.min(target);
    let bytes = jobs
        .checked_mul(std::mem::size_of::<Region>() + 128)
        .ok_or("Analysis workspace overflow")?;
    let _workspace = BudgetLease::reserve(
        "generation regions",
        bytes as u64,
        topology.memory.policy == crate::media_pipeline::types::MemoryPolicy::Yolo,
    )?;
    let ranges = (0..jobs)
        .map(|i| {
            let at = |k: usize| k * (area / jobs) + k.min(area % jobs);
            at(i)..at(i + 1)
        })
        .collect::<Vec<_>>();
    let (regions, receipt) = parallel_map_workers(
        topology,
        "generation loss",
        target,
        workers != 0,
        &ranges,
        |range| {
            let mut r = Region::empty();
            for i in range.clone() {
                let x = i % p.width;
                let y = i / p.width;
                if x == 0 {
                    check_cancel(stop)?;
                }
                r.bins[(p.pixel(i) as usize >> (p.depth - 6)).min(63)] += 1;
                if let Some(last) = prev {
                    r.difference += u64::from(p.pixel(i).abs_diff(last.pixel(i)));
                }
                if x > 0 {
                    r.edge(p, i, 1, x, p.width);
                }
                if y > 0 {
                    r.edge(p, i, p.width, y, p.height);
                }
                if x % 8 == 0 && y % 8 == 0 && x + 8 <= p.width && y + 8 <= p.height {
                    r.dct(p, i);
                }
            }
            Ok::<_, String>(r)
        },
    );
    let mut total = Region::empty();
    for r in regions {
        total.add(r?);
    }
    let scale = (1u64 << (p.depth - 8)) as f64;
    let avg = |i: usize| total.edges[i] as f64 / total.pairs[i].max(1) as f64 / scale;
    // Compare each direction to its own background. Horizontal texture
    // should neither create nor hide vertical discontinuities.
    let interior = (avg(0) + avg(4)) * 0.5;
    Ok(Spatial {
        luma: total.bins,
        ac: total.ac,
        mad: total.difference as f64 / area as f64 / scale,
        excess: [1, 2, 3].map(|i| (avg(i) - avg(0)).max(avg(i + 4) - avg(4)).max(0.0)),
        interior,
        ring: total.ringing as f64 / scale / total.strong.max(1) as f64,
        workers: receipt.threads,
    })
}

/// Test a series of peaks against a locally smooth single-quantization
/// histogram. Discard DC and the dead zone. Require repeated peaks above
/// Poisson counting noise, so a single missing bin is insufficient.
pub(super) fn comb(hist: &[u64; 64]) -> (f64, Option<usize>) {
    let mut best = (0.0, None);
    let mut gains = [0.0; 64];
    for k in 2..hist.len() - 1 {
        let n = hist[k] as f64;
        let baseline = (hist[k - 1] + hist[k + 1]) as f64 * 0.5;
        gains[k] = (n - baseline - 2.5 * (n + 0.5 * baseline).sqrt()).max(0.0);
    }
    let total = gains.iter().sum::<f64>();
    for period in 2..=(hist.len() - 2) / 2 {
        let mut excess = 0.0;
        let mut mass = 0.0;
        let mut supported = 0;
        for k in (period..hist.len() - 1).step_by(period) {
            let n = hist[k] as f64;
            let baseline = (hist[k - 1] + hist[k + 1]) as f64 * 0.5;
            if gains[k] > 0.0 {
                supported += 1;
            }
            excess += gains[k];
            mass += n + baseline;
        }
        if supported >= 2 {
            // A harmonic that explains only a fraction of the significant
            // peaks cannot win on two unusually clean tail bins alone.
            let score = excess / (mass + 32.0) * (excess / total).sqrt();
            if score > best.0 {
                best = (score, Some(period));
            }
        }
    }
    best
}

#[derive(Default, Clone, Copy)]
pub(super) struct Footprint {
    pub key: bool,
    pub b: bool,
    pub bytes: f64,
    pub activity: f64,
    pub change: f64,
    pub motion: f64,
}

/// Non-key peaks in prediction cost can recur where earlier intra
/// refreshes landed. Compare like picture types so ordinary B/P alternation
/// is not itself counted as periodic evidence.
pub(super) fn cadence(
    frames: &[Footprint],
    repetitions: usize,
    stop: &AtomicBool,
) -> Result<(f64, Option<usize>)> {
    let mut peaks = Vec::new();
    for b in [false, true] {
        let same: Vec<_> = frames
            .iter()
            .enumerate()
            .filter(|(_, f)| f.b == b && !f.key)
            .collect();
        for w in same.windows(3) {
            let [(left, a), (i, f), (right, c)] = w else {
                unreachable!()
            };
            if frames[*left..=*right].iter().any(|s| s.key) {
                continue;
            }
            let bytes = (f.bytes / a.bytes.max(c.bytes).max(1.0) - 1.0).max(0.0);
            let activity = (f.activity - a.activity.max(c.activity)).max(0.0);
            let change = ((f.change - a.change.max(c.change)) / (2.0 + f.change)).max(0.0);
            let motion = ((f.motion - a.motion.max(c.motion)) / (1.0 + f.motion)).max(0.0);
            let strength = (bytes.min(1.0) + activity + change + motion * 0.25).min(1.0);
            if strength > 0.2 && (activity > 0.0 || change > 0.0) && bytes > 0.0 {
                peaks.push((*i, strength));
            }
        }
    }
    peaks.sort_unstable_by_key(|p| p.0);
    let mut best = (0.0, None);
    if peaks.len() < repetitions {
        return Ok(best);
    }
    // Search observed spacings. Score in linear passes over the peaks and
    // count only opportunities that did not coincide with the current GOP.
    let periods: std::collections::BTreeSet<_> = peaks
        .windows(2)
        .map(|w| w[1].0 - w[0].0)
        .filter(|&p| p >= 2)
        .collect();
    for period in periods {
        check_cancel(stop)?;
        let mut phases = std::collections::BTreeMap::new();
        for &(i, s) in &peaks {
            let entry = phases.entry(i % period).or_insert((0usize, 0.0));
            entry.0 += 1;
            entry.1 += s;
        }
        for (phase, (n, sum)) in phases {
            if n < repetitions {
                continue;
            }
            let opportunities = (phase..frames.len())
                .step_by(period)
                .filter(|&i| !frames[i].key)
                .count();
            let purity = n as f64 / peaks.len() as f64;
            let score = sum / opportunities.max(1) as f64 * purity.sqrt();
            if score > best.0 {
                best = (score, Some(period));
            }
        }
    }
    Ok(best)
}
