//! The classical signal-processing core of stem separation.
//!
//! Everything here is implemented from scratch in pure Rust: an iterative
//! radix-2 fast Fourier transform, a short-time Fourier transform with a
//! periodic Hann window and overlap-add reconstruction, median filters along
//! the time and frequency axes (the harmonic/percussive decomposition), and
//! an autocorrelation-based repetition detector for the repeating-background
//! separation. No external model, runtime, program or service is involved.
//!
//! # Reconstruction invariant
//!
//! The analysis window and the synthesis window are the same periodic Hann
//! window and the hop is a quarter of the frame, so the squared-window sum
//! [`overlap_add_sum`] is a positive constant across the interior of the
//! padded signal and every output sample is covered by at least three full
//! windows. A stem is the masked spectrum overlapped and added back with that
//! same window, so a set of masks that sums to one across every time-frequency
//! bin reconstructs the mixture exactly, up to floating-point rounding. The
//! signal is padded with one full frame of zeros on each side before analysis
//! so no output sample depends on a truncated window.

use std::f32::consts::PI;
use std::sync::Mutex;

use crate::media_pipeline::compute::{parallel_for, parallel_map, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;

/// The analysis frame length in samples.
pub const FRAME_SIZE: usize = 4096;
/// The hop between analysis frames in samples: a quarter of the frame.
pub const HOP: usize = FRAME_SIZE / 4;

/// The error type every routine in this module returns.
pub type R<T> = Result<T, String>;

/// The compute topology under the active resource budget.
///
/// The shared memory budget lives inside this crate, so the topology is
/// built directly from it here instead of through the crate-root topology
/// helper, which only exists on the binary crate's wrapper module.
pub(crate) fn compute_topology() -> ComputeTopology {
    let shared = crate::memory_budget::shared_config()
        .to_policy(crate::memory_budget::measure_cached());
    let policy = match shared.mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    let ceiling_override = if policy == MemoryPolicy::Yolo {
        None
    } else {
        Some(shared.system_ceiling())
    };
    let mut topology = ComputeTopology::discover_with_memory(
        shared.capacity.system_total,
        ceiling_override,
        policy,
        false,
    );
    topology.memory.unified_memory = shared.capacity.unified;
    topology
}

/// A precomputed plan for the radix-2 fast Fourier transform of one length.
///
/// The twiddle factors of every butterfly stage are computed once with the
/// libm trigonometric functions and reused for every frame, which keeps the
/// per-frame cost free of trigonometric calls and the result independent of
/// the recurrence drift a naive angle accumulator would accumulate.
#[derive(Debug, Clone)]
pub struct FftPlan {
    n: usize,
    /// One table per stage; stage `s` holds `1 << s / 2` twiddles
    /// `(cos(-2 pi k / len), sin(-2 pi k / len))` for `k` below half the stage
    /// length.
    tables: Vec<Vec<(f32, f32)>>,
}

impl FftPlan {
    /// Build the transform plan for a power-of-two length.
    pub fn new(n: usize) -> R<Self> {
        if n < 2 || !n.is_power_of_two() {
            return Err(format!("the FFT length {n} is not a power of two above one"));
        }
        let stages = usize::BITS - n.leading_zeros();
        let mut tables = Vec::with_capacity(stages as usize);
        for stage in 1..stages as usize {
            let len = 1usize << stage;
            let mut table = Vec::with_capacity(len / 2);
            for k in 0..len / 2 {
                let angle = -2.0 * PI * (k as f32) / (len as f32);
                table.push((angle.cos(), angle.sin()));
            }
            tables.push(table);
        }
        Ok(Self { n, tables })
    }

    /// The transform length this plan serves.
    pub fn len(&self) -> usize {
        self.n
    }

    /// The forward transform, in place.
    pub fn forward(&self, re: &mut [f32], im: &mut [f32]) {
        debug_assert_eq!(re.len(), self.n);
        debug_assert_eq!(im.len(), self.n);
        bit_reverse_permute(re, im);
        for (stage, table) in self.tables.iter().enumerate() {
            let len = 1usize << (stage + 1);
            let half = len / 2;
            for base in (0..self.n).step_by(len) {
                for (k, &(wr, wi)) in table.iter().enumerate() {
                    let a = base + k;
                    let b = a + half;
                    let vr = re[b] * wr - im[b] * wi;
                    let vi = re[b] * wi + im[b] * wr;
                    re[b] = re[a] - vr;
                    im[b] = im[a] - vi;
                    re[a] += vr;
                    im[a] += vi;
                }
            }
        }
    }

    /// The inverse transform, in place, scaled by `1 / n`.
    ///
    /// The conjugate trick: negating the imaginary part, running the forward
    /// transform and negating it back yields `n` times the inverse, so both
    /// components carry the `1 / n` scale.
    pub fn inverse(&self, re: &mut [f32], im: &mut [f32]) {
        for value in im.iter_mut() {
            *value = -*value;
        }
        self.forward(re, im);
        let scale = 1.0 / self.n as f32;
        for (r, i) in re.iter_mut().zip(im.iter_mut()) {
            *r *= scale;
            *i = -*i * scale;
        }
    }
}

/// Permute `re`/`im` into bit-reversed order.
fn bit_reverse_permute(re: &mut [f32], im: &mut [f32]) {
    let n = re.len();
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j ^= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
}

/// The periodic Hann window of one frame.
pub fn hann_window(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| 0.5 - 0.5 * (2.0 * PI * (i as f32) / (n as f32)).cos())
        .collect()
}

/// One channel's analysis of a padded signal.
#[derive(Debug, Clone)]
pub struct ChannelAnalysis {
    /// Real parts of the windowed spectrum, `frames * bins` row-major.
    pub re: Vec<f32>,
    /// Imaginary parts of the windowed spectrum, `frames * bins` row-major.
    pub im: Vec<f32>,
    /// Magnitudes of the windowed spectrum, `frames * bins` row-major.
    pub mag: Vec<f32>,
    pub frames: usize,
    pub bins: usize,
    /// The length of the analysed signal, before padding.
    pub length: usize,
    /// The zero padding added to each side of the signal, in samples.
    pub pad: usize,
    /// The hop between frames, in samples.
    pub hop: usize,
    /// The analysis (and synthesis) window.
    pub window: Vec<f32>,
    /// The squared-window overlap-add sum across the padded signal.
    pub sumwin: Vec<f32>,
}

impl ChannelAnalysis {
    /// The index of one frame/bin cell in the row-major arrays.
    #[inline]
    pub fn index(&self, frame: usize, bin: usize) -> usize {
        frame * self.bins + bin
    }
}

/// Analyse one channel of samples into a padded short-time Fourier transform.
///
/// The signal gains `FRAME_SIZE` zeros on each side so every frame of the
/// transform is a full window and every sample of the padded signal is covered
/// by at least three full windows during overlap-add reconstruction. The
/// per-frame transforms are independent and run on the shared compute pool;
/// each task returns its own interleaved spectrum row and the rows are
/// assembled in frame order, so the result never depends on thread timing.
pub fn analyse_channel(samples: &[f32], plan: &FftPlan) -> ChannelAnalysis {
    let frame = plan.len();
    let hop = HOP;
    let pad = frame;
    let mut padded_len = samples.len() + 2 * pad;
    // Round the padded length up so the last frame fits exactly.
    let tail = (padded_len - frame) % hop;
    if tail != 0 {
        padded_len += hop - tail;
    }
    let frames = (padded_len - frame) / hop + 1;
    let bins = frame / 2 + 1;

    let mut padded = vec![0.0f32; padded_len];
    padded[pad..pad + samples.len()].copy_from_slice(samples);

    let window = hann_window(frame);
    let sumwin = overlap_add_sum(padded_len, frame, hop);

    let topology = compute_topology();
    let items: Vec<usize> = (0..frames).collect();
    let (rows, _) = parallel_map(&topology, "stem-separation-analysis", &items, |&index| {
        let start = index * hop;
        let mut spectrum_re = vec![0.0f32; frame];
        let mut spectrum_im = vec![0.0f32; frame];
        for slot in 0..frame {
            spectrum_re[slot] = padded[start + slot] * window[slot];
            spectrum_im[slot] = 0.0;
        }
        plan.forward(&mut spectrum_re, &mut spectrum_im);
        // One interleaved row per frame: real, imaginary and magnitude of
        // every bin, in bin order.
        let mut row = Vec::with_capacity(3 * bins);
        for bin in 0..bins {
            let rr = spectrum_re[bin];
            let ii = spectrum_im[bin];
            row.push(rr);
            row.push(ii);
            row.push((rr * rr + ii * ii).sqrt());
        }
        row
    });

    let mut re = vec![0.0f32; frames * bins];
    let mut im = vec![0.0f32; frames * bins];
    let mut mag = vec![0.0f32; frames * bins];
    for (index, row) in rows.iter().enumerate() {
        let base = index * bins;
        for bin in 0..bins {
            re[base + bin] = row[3 * bin];
            im[base + bin] = row[3 * bin + 1];
            mag[base + bin] = row[3 * bin + 2];
        }
    }

    ChannelAnalysis {
        re,
        im,
        mag,
        frames,
        bins,
        length: samples.len(),
        pad,
        hop,
        window,
        sumwin,
    }
}

/// The squared-window overlap-add sum across a padded signal of `padded_len`
/// samples. Every interior sample is covered by at least three full windows,
/// so the sum is a positive constant there; the guard keeps the division in
/// [`synthesise_channel`] finite even at a pathological edge.
pub fn overlap_add_sum(padded_len: usize, frame: usize, hop: usize) -> Vec<f32> {
    let mut sum = vec![0.0f32; padded_len];
    let window = hann_window(frame);
    let frames = padded_len.saturating_sub(frame) / hop + 1;
    for index in 0..frames {
        let start = index * hop;
        for slot in 0..frame {
            sum[start + slot] += window[slot] * window[slot];
        }
    }
    sum.iter_mut().for_each(|value| *value = value.max(1.0e-8));
    sum
}

/// Overlap-add one masked spectrum back into the time domain.
///
/// `masked_re`/`masked_im` hold the masked analysis spectrum
/// (`frames * bins` row-major); the result is the padded reconstruction with
/// the analysis padding trimmed away, so it carries exactly the length of the
/// signal that was analysed. The reconstruction is linear in the masks: no
/// clamping is applied, so a set of masks summing to one reproduces the
/// mixture sample for sample up to rounding.
pub fn synthesise_channel(
    analysis: &ChannelAnalysis,
    plan: &FftPlan,
    masked_re: &[f32],
    masked_im: &[f32],
) -> Vec<f32> {
    let frame = plan.len();
    let bins = analysis.bins;
    // The analysis covered the padded signal up to the end of its last
    // frame, which starts at (frames - 1) * hop and spans one full frame.
    let padded_len = (analysis.frames - 1) * analysis.hop + frame;
    let mut accumulated = vec![0.0f64; padded_len];

    let mut spectrum_re = vec![0.0f32; frame];
    let mut spectrum_im = vec![0.0f32; frame];
    let mut time = vec![0.0f32; frame];

    for index in 0..analysis.frames {
        spectrum_re[0] = masked_re[index * bins];
        spectrum_im[0] = 0.0;
        if bins > 1 {
            spectrum_re[bins - 1] = masked_re[index * bins + bins - 1];
            spectrum_im[bins - 1] = 0.0;
        }
        for bin in 1..bins - 1 {
            spectrum_re[bin] = masked_re[index * bins + bin];
            spectrum_im[bin] = masked_im[index * bins + bin];
            spectrum_re[frame - bin] = spectrum_re[bin];
            spectrum_im[frame - bin] = -spectrum_im[bin];
        }
        plan.inverse(&mut spectrum_re, &mut spectrum_im);
        let start = index * analysis.hop;
        for slot in 0..frame {
            time[slot] = spectrum_re[slot] * analysis.window[slot];
        }
        for slot in 0..frame {
            accumulated[start + slot] += f64::from(time[slot]);
        }
    }

    let trimmed = analysis.length.min(padded_len.saturating_sub(analysis.pad));
    let mut out = vec![0.0f32; trimmed];
    for index in 0..trimmed {
        let value = accumulated[analysis.pad + index] / f64::from(analysis.sumwin[analysis.pad + index]);
        out[index] = if value.is_finite() { value as f32 } else { 0.0 };
    }
    out
}

/// The index offsets of one median window: `kernel` consecutive offsets
/// centred on zero, `-(kernel / 2)` through `kernel / 2` inclusive.
fn median_offsets(kernel: usize) -> Vec<i64> {
    let half = (kernel / 2) as i64;
    (-half..=half).collect()
}

/// Median-filter the magnitude spectrogram along the time axis.
///
/// Each cell becomes the median of the cells in its column over a window of
/// `kernel` frames (odd), with the edges replicated. Sustained harmonic energy
/// survives; isolated transients are removed. The work is spread across the
/// frequency bins, which are independent of one another.
pub fn median_filter_time(mag: &[f32], frames: usize, bins: usize, kernel: usize) -> Vec<f32> {
    let kernel = kernel.max(3) | 1;
    let offsets = median_offsets(kernel);
    let topology = compute_topology();
    let items: Vec<usize> = (0..bins).collect();
    // Each task filters one frequency column independently; the columns come
    // back in item order and are transposed into the row-major layout.
    let (columns, _) = parallel_map(
        &topology,
        "stem-separation-harmonic-median",
        &items,
        |&bin| {
            let mut window = vec![0.0f32; kernel];
            let mut column = vec![0.0f32; frames];
            for frame in 0..frames {
                for (slot, &offset) in offsets.iter().enumerate() {
                    let index = (frame as i64 + offset).clamp(0, frames as i64 - 1) as usize;
                    window[slot] = mag[index * bins + bin];
                }
                window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                column[frame] = window[kernel / 2];
            }
            column
        },
    );
    let mut out = vec![0.0f32; frames * bins];
    for (bin, column) in columns.iter().enumerate() {
        for frame in 0..frames {
            out[frame * bins + bin] = column[frame];
        }
    }
    out
}

/// Median-filter the magnitude spectrogram along the frequency axis.
///
/// Each cell becomes the median of the cells in its row over a window of
/// `kernel` bins (odd), with the edges replicated. Isolated transient energy
/// survives; sustained harmonic ridges are removed. The work is spread across
/// the frames, which are independent of one another.
pub fn median_filter_freq(mag: &[f32], frames: usize, bins: usize, kernel: usize) -> Vec<f32> {
    let kernel = kernel.max(3) | 1;
    let offsets = median_offsets(kernel);
    let topology = compute_topology();
    let items: Vec<usize> = (0..frames).collect();
    // Each task filters one time frame independently; the rows come back in
    // item order and concatenate straight into the row-major layout.
    let (rows, _) = parallel_map(
        &topology,
        "stem-separation-percussive-median",
        &items,
        |&frame| {
            let mut window = vec![0.0f32; kernel];
            let row = frame * bins;
            let mut filtered = vec![0.0f32; bins];
            for bin in 0..bins {
                for (slot, &offset) in offsets.iter().enumerate() {
                    let index = (bin as i64 + offset).clamp(0, bins as i64 - 1) as usize;
                    window[slot] = mag[row + index];
                }
                window.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
                filtered[bin] = window[kernel / 2];
            }
            filtered
        },
    );
    let mut out = Vec::with_capacity(frames * bins);
    for row in rows {
        out.extend_from_slice(&row);
    }
    out
}

/// Detect the dominant repetition of a magnitude envelope along the time axis.
///
/// Every bin's envelope is normalised to zero mean and unit variance, then the
/// autocorrelation of each bin at every lag up to `max_lag` is computed. The
/// lag whose total correlation across all bins is largest is the dominant
/// repetition period, and each bin's correlation at that lag - clamped to the
/// closed unit interval - is its repeating-background self-similarity. A mix
/// with no detectable repetition reports a period of zero and all-zero
/// similarities. The per-bin work runs on the shared compute pool.
pub fn repetition_analysis(
    env: &[f32],
    frames: usize,
    bins: usize,
    max_lag: usize,
) -> (usize, Vec<f32>) {
    if frames < 8 || bins == 0 {
        return (0, vec![0.0; bins]);
    }
    let max_lag = max_lag.clamp(1, frames / 2);
    let stride = max_lag + 1;

    // Normalise each bin envelope to zero mean and unit variance.
    let mut mean = vec![0.0f64; bins];
    for bin in 0..bins {
        let mut total = 0.0f64;
        for frame in 0..frames {
            total += f64::from(env[frame * bins + bin]);
        }
        mean[bin] = total / frames as f64;
    }
    let mut scale = vec![0.0f64; bins];
    for bin in 0..bins {
        let mut total = 0.0f64;
        for frame in 0..frames {
            let delta = f64::from(env[frame * bins + bin]) - mean[bin];
            total += delta * delta;
        }
        scale[bin] = if total > 1.0e-12 {
            1.0 / (total / frames as f64).sqrt()
        } else {
            0.0
        };
    }

    // Each bin's correlation row is independent; the rows come back in bin
    // order and the per-lag totals are summed over them in that order.
    let topology = compute_topology();
    let items: Vec<usize> = (0..bins).collect();
    let (rows, _) = parallel_map(&topology, "stem-separation-repetition", &items, |&bin| {
        let mut row = vec![0.0f32; stride];
        for lag in 1..=max_lag {
            let mut total = 0.0f64;
            let span = frames - lag;
            for frame in 0..span {
                let a = (f64::from(env[frame * bins + bin]) - mean[bin]) * scale[bin];
                let b = (f64::from(env[(frame + lag) * bins + bin]) - mean[bin]) * scale[bin];
                total += a * b;
            }
            row[lag] = (total / span as f64).clamp(-1.0, 1.0) as f32;
        }
        row
    });

    let mut lag_totals = vec![0.0f64; stride];
    for row in rows.iter() {
        for lag in 1..=max_lag {
            lag_totals[lag] += f64::from(row[lag]);
        }
    }
    let mut best_lag = 0usize;
    let mut best_total = 0.0f64;
    for lag in 1..=max_lag {
        if lag_totals[lag] > best_total {
            best_total = lag_totals[lag];
            best_lag = lag;
        }
    }
    // A period is only real when the mix correlates with its own shift.
    if best_total < 0.08 * bins as f64 {
        return (0, vec![0.0; bins]);
    }
    let sim = rows
        .iter()
        .map(|row| row[best_lag].max(0.0))
        .collect();
    (best_lag, sim)
}

/// A one-dimensional moving average with an odd window, edges replicated.
pub fn moving_average(values: &[f32], len: usize, window: usize) -> Vec<f32> {
    let window = window.max(1) | 1;
    if window == 1 {
        return values.to_vec();
    }
    let offsets = median_offsets(window);
    let mut out = vec![0.0f32; len];
    for index in 0..len {
        let mut total = 0.0f64;
        let mut count = 0usize;
        for &offset in offsets.iter() {
            let neighbour = (index as i64 + offset).clamp(0, len as i64 - 1) as usize;
            total += f64::from(values[neighbour]);
            count += 1;
        }
        out[index] = (total / count as f64) as f32;
    }
    out
}

/// Smooth one mask spectrogram: a moving average along time, then along
/// frequency. The window widths grow with the requested mask softness, so a
/// softness of zero leaves the mask untouched. The two axes are independent
/// of one another within each pass and run on the shared compute pool.
pub fn smooth_mask(
    mask: &mut [f32],
    frames: usize,
    bins: usize,
    time_window: usize,
    freq_window: usize,
) {
    if time_window > 1 {
        let source = mask.to_vec();
        let smoothed = Mutex::new(vec![0.0f32; frames * bins]);
        parallel_for(bins, |bin| {
            let column: Vec<f32> = (0..frames).map(|frame| source[frame * bins + bin]).collect();
            let result = moving_average(&column, frames, time_window);
            let mut guard = smoothed.lock().expect("the smoothing state is never poisoned");
            for frame in 0..frames {
                guard[frame * bins + bin] = result[frame];
            }
        });
        let smoothed = smoothed.into_inner().expect("the smoothing state is never poisoned");
        mask.copy_from_slice(&smoothed);
    }
    if freq_window > 1 {
        let source = mask.to_vec();
        let smoothed = Mutex::new(vec![0.0f32; frames * bins]);
        parallel_for(frames, |frame| {
            let row: Vec<f32> = (0..bins).map(|bin| source[frame * bins + bin]).collect();
            let result = moving_average(&row, bins, freq_window);
            let mut guard = smoothed.lock().expect("the smoothing state is never poisoned");
            for bin in 0..bins {
                guard[frame * bins + bin] = result[bin];
            }
        });
        let smoothed = smoothed.into_inner().expect("the smoothing state is never poisoned");
        mask.copy_from_slice(&smoothed);
    }
}

/// Clamp every cell of a mask into the closed unit interval.
pub fn clamp_mask(mask: &mut [f32]) {
    mask.iter_mut().for_each(|value| *value = value.clamp(0.0, 1.0));
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fft_matches_the_direct_dft_on_a_known_signal() {
        let n = 64;
        let plan = FftPlan::new(n).expect("the plan builds");
        let mut re = vec![0.0f32; n];
        let mut im = vec![0.0f32; n];
        // A cosine at bin 3 plus a DC offset.
        for k in 0..n {
            re[k] = 0.25 + (2.0 * PI * 3.0 * (k as f32) / (n as f32)).cos();
        }
        plan.forward(&mut re, &mut im);
        // The tone at bin 3 gives a real peak of n/2 with a mirror at n-3.
        assert!((re[3] - (n as f32) / 2.0).abs() < 1.0e-3, "bin 3 real {}", re[3]);
        assert!(im[3].abs() < 1.0e-3, "bin 3 imaginary {}", im[3]);
        assert!((re[n - 3] - (n as f32) / 2.0).abs() < 1.0e-3);
        // DC lands in bin 0 scaled by n.
        assert!((re[0] / (n as f32) - 0.25).abs() < 1.0e-4, "dc {}", re[0]);
        // Every other bin is silence.
        for bin in 1..n {
            if bin == 3 || bin == n - 3 || bin == 0 {
                continue;
            }
            let magnitude = (re[bin] * re[bin] + im[bin] * im[bin]).sqrt();
            assert!(magnitude < 1.0e-2, "bin {bin} leaks {magnitude}");
        }
    }

    #[test]
    fn fft_inverse_round_trips() {
        let n = 256;
        let plan = FftPlan::new(n).expect("the plan builds");
        let original_re: Vec<f32> = (0..n).map(|k| ((k * 37) % 251) as f32 / 251.0 - 0.5).collect();
        let original_im: Vec<f32> = (0..n).map(|k| ((k * 91) % 199) as f32 / 199.0 - 0.5).collect();
        let mut re = original_re.clone();
        let mut im = original_im.clone();
        plan.forward(&mut re, &mut im);
        plan.inverse(&mut re, &mut im);
        for k in 0..n {
            assert!((re[k] - original_re[k]).abs() < 1.0e-4, "sample {k}");
            assert!((im[k] - original_im[k]).abs() < 1.0e-4, "sample {k}");
        }
    }

    #[test]
    fn overlap_add_sum_is_a_positive_constant_in_the_interior() {
        let frame = 64;
        let hop = 16;
        let padded = 4096;
        let sum = overlap_add_sum(padded, frame, hop);
        let first = sum[frame];
        for value in &sum[frame..padded - frame] {
            assert!((value - first).abs() < 1.0e-5, "the sum drifts: {value} vs {first}");
            assert!(*value > 0.0);
        }
    }

    #[test]
    fn analysing_then_synthesising_without_a_mask_reconstructs_the_signal() {
        let plan = FftPlan::new(FRAME_SIZE).expect("the plan builds");
        let signal: Vec<f32> = (0..200_000)
            .map(|k| {
                let t = k as f32 / 44_100.0;
                (0.4 * (2.0 * PI * 440.0 * t).sin() + 0.2 * (2.0 * PI * 1_320.0 * t).sin())
                    .max(-1.0)
                    .min(1.0)
            })
            .collect();
        let analysis = analyse_channel(&signal, &plan);
        let rebuilt =
            synthesise_channel(&analysis, &plan, &analysis.re.clone(), &analysis.im.clone());
        assert_eq!(rebuilt.len(), signal.len());
        let mut worst = 0.0f32;
        for k in 0..signal.len() {
            worst = worst.max((rebuilt[k] - signal[k]).abs());
        }
        assert!(worst < 1.0e-3, "the worst reconstruction error is {worst}");
    }

    #[test]
    fn the_time_median_keeps_a_sustained_tone_and_removes_an_isolated_spike() {
        let frames = 64;
        let bins = 32;
        let mut mag = vec![0.0f32; frames * bins];
        // A sustained tone in bin 4 and a one-frame spike in bin 20.
        for frame in 0..frames {
            mag[frame * bins + 4] = 1.0 + 0.05 * (frame as f32 / 7.0).sin();
            mag[frame * bins + 20] = 0.02;
        }
        mag[32 * bins + 20] = 5.0;
        let filtered = median_filter_time(&mag, frames, bins, 17);
        // The sustained tone survives at its level.
        for frame in 0..frames {
            assert!(
                (filtered[frame * bins + 4] - 1.0).abs() < 0.1,
                "the tone at frame {frame} reads {}",
                filtered[frame * bins + 4]
            );
        }
        // One large cell out of a seventeen-frame window never reaches the
        // median, so the isolated spike is gone everywhere, its own frame
        // included.
        for frame in 0..frames {
            assert!(
                filtered[frame * bins + 20] < 0.2,
                "the spike survives at frame {frame}: {}",
                filtered[frame * bins + 20]
            );
        }
    }

    #[test]
    fn the_frequency_median_keeps_a_broadband_ridge_and_removes_a_narrow_tone() {
        let frames = 32;
        let bins = 64;
        let mut mag = vec![0.0f32; frames * bins];
        for frame in 0..frames {
            mag[frame * bins + 10] = 0.05;
            mag[frame * bins + 40] = 0.05;
        }
        // A broadband transient ridge across twelve bins of one frame, wider
        // than half of the seventeen-bin median window.
        for bin in 26..38 {
            mag[16 * bins + bin] = 4.0;
        }
        let filtered = median_filter_freq(&mag, frames, bins, 17);
        // The narrowband tones are removed at every frame: one or two
        // non-zero cells out of a seventeen-bin window never reach the
        // median.
        for frame in 0..frames {
            assert!(
                filtered[frame * bins + 10] < 0.02,
                "the narrow tone at bin 10 survives at frame {frame}"
            );
            assert!(
                filtered[frame * bins + 40] < 0.02,
                "the narrow tone at bin 40 survives at frame {frame}"
            );
        }
        // The broadband ridge survives at its centre and is cut at its edges.
        assert!(filtered[16 * bins + 32] > 1.0, "the ridge survives");
        assert!(filtered[16 * bins + 24] < 0.2);
        assert!(filtered[16 * bins + 40] < 0.2);
        assert!(filtered[0 * bins + 32] < 0.2);
    }

    #[test]
    fn repetition_analysis_finds_a_periodic_pattern() {
        let frames = 256;
        let bins = 16;
        let period = 12;
        let mut env = vec![0.0f32; frames * bins];
        for frame in 0..frames {
            for bin in 0..bins {
                // Every bin repeats with the same period, phase-shifted per bin.
                let phase = (frame as f32 % period as f32) / period as f32;
                env[frame * bins + bin] =
                    0.5 + 0.5 * (2.0 * PI * (phase + (bin as f32) / (bins as f32))).cos();
            }
        }
        let (lag, sim) = repetition_analysis(&env, frames, bins, 48);
        assert_eq!(lag, period, "the period is {lag}");
        for value in &sim {
            assert!(*value > 0.8, "the self-similarity reads {value}");
        }
    }

    #[test]
    fn repetition_analysis_reports_nothing_for_noise() {
        let frames = 512;
        let bins = 8;
        // A deterministic pseudo-noise envelope with no repetition.
        let mut state = 0x2545_F491_u32;
        let mut env = vec![0.0f32; frames * bins];
        for cell in env.iter_mut() {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            *cell = (state >> 8) as f32 / 16_777_216.0;
        }
        let (lag, sim) = repetition_analysis(&env, frames, bins, 64);
        assert_eq!(lag, 0, "noise reports no period, got {lag}");
        assert!(sim.iter().all(|value| *value == 0.0));
    }

    #[test]
    fn moving_average_preserves_a_constant_and_the_identity() {
        let values = vec![0.25f32; 100];
        let smoothed = moving_average(&values, 100, 9);
        for value in &smoothed {
            assert!((value - 0.25).abs() < 1.0e-6);
        }
        let identity = moving_average(&values, 100, 1);
        assert_eq!(identity, values);
    }

    #[test]
    fn mask_smoothing_leaves_a_zero_softness_mask_untouched() {
        let mut mask = vec![0.5f32; 32 * 16];
        smooth_mask(&mut mask, 32, 16, 1, 1);
        assert!(mask.iter().all(|value| *value == 0.5));
    }
}