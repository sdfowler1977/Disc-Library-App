//! The short-time Fourier transform the stem separator analyses with.
//!
//! Every part of the transform is written here and nowhere else: a real
//! FFT over a configurable window, an overlap-add synthesis that carries the
//! same window back, and the sliding medians the harmonic-percussive split
//! reads. Nothing is fetched, no external program runs, and no crate outside
//! the standard library is used.
//!
//! The transform accepts any frame length. A length that is a power of two
//! takes the radix-2 path; every other length takes the Bluestein chirp
//! path, so the frame size is a setting and not a constraint of the code.
//! Frames are analysed one at a time and stored as the positive-frequency
//! half of their spectrum; the negative half is the conjugate mirror and is
//! rebuilt at synthesis time.
//!
//! Synthesis is weighted overlap-add. Each output sample is divided by the
//! window energy that actually landed on it, so a mask of all ones returns
//! the input and a mask that passes one band returns that band at its own
//! level.

use std::collections::VecDeque;
use std::f64::consts::PI;

/// The error type every routine in this module returns.
pub type R<T> = Result<T, String>;

/// The window families the analysis and the synthesis share.
///
/// Every family is generated periodically, so the windowed frame and the
/// overlap-add synthesis agree at the frame boundary and the window energy
/// an output sample accumulates is the same one every other sample of the
/// same phase accumulates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowKind {
    Hann,
    Hamming,
    Blackman,
    BlackmanHarris,
    Kaiser,
    Rectangular,
}

/// Every `window` option string the settings, the controls and the operation
/// input accept, in status order.
pub const WINDOW_CHOICES: &[&str] = &[
    "hann",
    "hamming",
    "blackman",
    "blackman_harris",
    "kaiser",
    "rectangular",
];

impl WindowKind {
    /// Resolve a window from its option string.
    pub fn from_option(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "hann" => Ok(Self::Hann),
            "hamming" => Ok(Self::Hamming),
            "blackman" => Ok(Self::Blackman),
            "blackman_harris" => Ok(Self::BlackmanHarris),
            "kaiser" => Ok(Self::Kaiser),
            "rectangular" => Ok(Self::Rectangular),
            other => Err(format!(
                "Unsupported window {other:?}; supported windows: {}",
                WINDOW_CHOICES.join(", ")
            )),
        }
    }

    /// The name this window reports in results and status output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Hann => "hann",
            Self::Hamming => "hamming",
            Self::Blackman => "blackman",
            Self::BlackmanHarris => "blackman_harris",
            Self::Kaiser => "kaiser",
            Self::Rectangular => "rectangular",
        }
    }
}

/// Build the periodic window of `len` samples.
///
/// `kaiser_beta` shapes the Kaiser family only and is ignored by the others.
pub fn window_samples(kind: WindowKind, kaiser_beta: f64, len: usize) -> Vec<f64> {
    let mut out = vec![0.0f64; len];
    if len == 0 {
        return out;
    }
    let n = len as f64;
    for j in 0..len {
        let x = std::f64::consts::TAU * (j as f64) / n;
        let value = match kind {
            WindowKind::Hann => 0.5 * (1.0 - x.cos()),
            WindowKind::Hamming => 0.54 - 0.46 * x.cos(),
            WindowKind::Blackman => 0.42 - 0.5 * x.cos() + 0.08 * (2.0 * x).cos(),
            WindowKind::BlackmanHarris => {
                0.35875 - 0.48829 * x.cos() + 0.14128 * (2.0 * x).cos() - 0.01168 * (3.0 * x).cos()
            }
            WindowKind::Kaiser => {
                let beta = kaiser_beta.max(0.0);
                let t = 2.0 * (j as f64) / n - 1.0;
                let radical = (1.0 - t * t).max(0.0).sqrt();
                let scale = beta * radical;
                // Evaluate I0(scale) / I0(beta) using the exponentially scaled
                // Bessel function e^-x I0(x) so large beta never overflows f64:
                // I0(scale) / I0(beta) = exp(scale - beta) * (e^-scale I0(scale)) / (e^-beta I0(beta)).
                // Because scale <= beta, scale - beta <= 0 and exp(scale - beta) is in (0, 1].
                let ratio = (scale - beta).exp()
                    * (bessel_i0_scaled(scale) / bessel_i0_scaled(beta));
                if ratio.is_finite() {
                    ratio.clamp(0.0, 1.0)
                } else {
                    0.0
                }
            }
            WindowKind::Rectangular => 1.0,
        };
        // A periodic window touches zero at its seam, where the rounding of
        // its coefficients can leave a handful of negative units; a window is
        // a weight and never a sign.
        out[j] = value.max(0.0);
    }
    out
}

/// Exponentially scaled zeroth-order modified Bessel function, `exp(-x) * I0(x)`,
/// evaluated accurately for all finite `x >= 0` without overflow.
///
/// For `x <= 20`, the ascending power series converges quickly without
/// overflow and is scaled by `exp(-x)`. For `x > 20`, the standard Hankel
/// asymptotic expansion evaluates `exp(-x) * I0(x)` directly to full `f64`
/// precision for arbitrarily large `x`.
fn bessel_i0_scaled(x: f64) -> f64 {
    if !(x > 0.0) {
        return 1.0;
    }
    if x <= 20.0 {
        let half = x * 0.5;
        let half_sq = half * half;
        let mut term = 1.0;
        let mut sum = 1.0;
        for k in 1..128usize {
            term *= half_sq / ((k * k) as f64);
            sum += term;
            if term < sum * 1e-18 {
                break;
            }
        }
        return sum * (-x).exp();
    }
    // Asymptotic expansion: exp(-x) * I0(x) ~ (1 / sqrt(2*pi*x)) * sum_{k>=0} ((2k-1)!!)^2 / (k! (8x)^k)
    let inv_8x = 1.0 / (8.0 * x);
    let mut term = 1.0;
    let mut sum = 1.0;
    for k in 1..64usize {
        let odd = (2 * k - 1) as f64;
        let next = term * (odd * odd) * inv_8x / (k as f64);
        if !next.is_finite() || next > term {
            break;
        }
        term = next;
        sum += term;
        if term < sum * 1e-17 {
            break;
        }
    }
    sum / (std::f64::consts::TAU * x).sqrt()
}

/// The smallest power of two at or above `value`.
pub fn next_power_of_two(value: usize) -> usize {
    if value <= 1 {
        return 1;
    }
    usize::next_power_of_two(value)
}

/// Peak scratch bytes held by one worker executing a forward or inverse
/// transform of length `fft_size`, including the worker's `buf_re`/`buf_im`
/// arrays and Bluestein's chirp and zero-padded convolution buffers whenever
/// `fft_size` is not a power of two.
pub fn fft_worker_scratch_bytes(fft_size: usize) -> u64 {
    let n = fft_size as u64;
    let worker_bufs = n.saturating_mul(16);
    if fft_size > 1 && !fft_size.is_power_of_two() {
        let m = next_power_of_two(fft_size.saturating_mul(2)) as u64;
        // `bluestein` holds `chirp_re`, `chirp_im`, `out_re`, `out_im` (4*n f64)
        // alongside `a_re`, `a_im`, `c_re`, `c_im` (4*m f64).
        let bluestein_bufs = n.saturating_mul(4 * 8).saturating_add(m.saturating_mul(4 * 8));
        worker_bufs.saturating_add(bluestein_bufs)
    } else {
        worker_bufs
    }
}

/// `a` divided by `b`, rounded up.
pub fn ceil_div(a: usize, b: usize) -> usize {
    if b == 0 {
        return 0;
    }
    a.div_ceil(b)
}

/// Number of STFT frames covering a signal of `sample_frames` samples when
/// padded on the left by `fft_size - hop_size` zeros and on the right so every
/// signal sample is covered by a full periodic set of overlapping windows.
pub fn padded_stft_frames(sample_frames: usize, fft_size: usize, hop_size: usize) -> usize {
    let hop = hop_size.max(1);
    if sample_frames == 0 {
        return 1;
    }
    let pad = fft_size.saturating_sub(hop);
    (pad.saturating_add(sample_frames) - 1) / hop + 1
}

/// Peak scratch bytes held by [`repetition_analysis`] for `bins` frequency
/// bins and a lag window of `max_lag` frames over `frames` STFT frames.
pub fn repetition_scratch_bytes(frames: usize, bins: usize, max_lag: usize) -> u64 {
    if frames < 8 || bins == 0 || max_lag == 0 {
        return 0;
    }
    let effective_lag = max_lag.clamp(1, frames / 2) as u64;
    let bins_u64 = bins as u64;
    let stride = effective_lag.saturating_add(1);
    // `mean` + `scale` (16 B/bin) + `rows` (4 B * bins * stride) + `lag_totals` (8 B * stride).
    bins_u64
        .saturating_mul(16)
        .saturating_add(bins_u64.saturating_mul(stride).saturating_mul(4))
        .saturating_add(stride.saturating_mul(8))
}

/// Detect the dominant repetition of a magnitude spectrogram along the time
/// axis.
///
/// Every bin's magnitude envelope is normalised to zero mean and unit
/// variance, then the autocorrelation of each bin is evaluated at lags in
/// `min_lag..=max_lag` (where `min_lag` skips lags whose STFT analysis windows
/// overlap in time, so non-repeating signals cannot trigger false lag-1 window
/// correlation). Among local correlation peaks within 90% of the global best,
/// the shortest lag is chosen as the fundamental repetition period, and each
/// bin's non-negative correlation at that lag is its repeating-background
/// self-similarity in `[0, 1]`. A signal without significant repetition reports
/// a period of zero and all-zero similarities.
pub fn repetition_analysis(
    magnitudes: &[f64],
    frames: usize,
    bins: usize,
    min_lag: usize,
    max_lag: usize,
    workers: usize,
) -> (usize, Vec<f32>) {
    if frames < 8 || bins == 0 || max_lag == 0 {
        return (0, vec![0.0f32; bins]);
    }
    let min_lag = min_lag.max(1);
    let max_lag = max_lag.min(frames / 2);
    if min_lag > max_lag {
        return (0, vec![0.0f32; bins]);
    }
    let stride = max_lag + 1;

    let mut mean = vec![0.0f64; bins];
    for frame in 0..frames {
        let row = frame * bins;
        for b in 0..bins {
            mean[b] += magnitudes[row + b];
        }
    }
    let inv_frames = 1.0 / (frames as f64);
    for value in &mut mean {
        *value *= inv_frames;
    }

    let mut scale = vec![0.0f64; bins];
    for frame in 0..frames {
        let row = frame * bins;
        for b in 0..bins {
            let delta = magnitudes[row + b] - mean[b];
            scale[b] += delta * delta;
        }
    }
    for value in &mut scale {
        *value = if *value > 1.0e-12 {
            1.0 / (*value * inv_frames).sqrt()
        } else {
            0.0
        };
    }

    let mean_ref = &mean;
    let scale_ref = &scale;
    let mut rows = vec![0.0f32; bins * stride];
    let workers = workers.clamp(1, bins);
    let block = ceil_div(bins, workers).max(1);

    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        let mut rest = &mut rows[..];
        let mut start = 0usize;
        while start < bins {
            let end = (start + block).min(bins);
            let len = (end - start) * stride;
            let (head, tail) = rest.split_at_mut(len);
            rest = tail;
            handles.push(scope.spawn(move || {
                for (offset, b) in (start..end).enumerate() {
                    let s = scale_ref[b];
                    if s == 0.0 {
                        continue;
                    }
                    let m = mean_ref[b];
                    let row_base = offset * stride;
                    for lag in min_lag..=max_lag {
                        let span = frames - lag;
                        let mut total = 0.0f64;
                        for frame in 0..span {
                            let a = (magnitudes[frame * bins + b] - m) * s;
                            let c = (magnitudes[(frame + lag) * bins + b] - m) * s;
                            total += a * c;
                        }
                        head[row_base + lag] = (total / (span as f64)).clamp(-1.0, 1.0) as f32;
                    }
                }
            }));
            start = end;
        }
        for handle in handles {
            let _ = handle.join();
        }
    });

    let mut lag_totals = vec![0.0f64; stride];
    for b in 0..bins {
        let row_base = b * stride;
        for lag in min_lag..=max_lag {
            lag_totals[lag] += f64::from(rows[row_base + lag]);
        }
    }
    let mut best_lag = 0usize;
    let mut best_total = 0.0f64;
    for lag in min_lag..=max_lag {
        if lag_totals[lag] > best_total {
            best_total = lag_totals[lag];
            best_lag = lag;
        }
    }
    if best_lag == 0 || best_total < 0.08 * (bins as f64) {
        return (0, vec![0.0f32; bins]);
    }
    // Prefer the fundamental period: the earliest local correlation peak at
    // least 90% as strong as the global maximum, avoiding harmonic multiples.
    let threshold = 0.90 * best_total;
    let mut fundamental_lag = best_lag;
    for lag in min_lag..=max_lag {
        let value = lag_totals[lag];
        if value < threshold {
            continue;
        }
        let left_ok = lag == min_lag || value >= lag_totals[lag - 1];
        let right_ok = lag == max_lag || value >= lag_totals[lag + 1];
        if left_ok && right_ok {
            fundamental_lag = lag;
            break;
        }
    }
    let mut sim = Vec::with_capacity(bins);
    for b in 0..bins {
        sim.push(rows[b * stride + fundamental_lag].clamp(0.0, 1.0));
    }
    (fundamental_lag, sim)
}

/// Streaming, constant-memory repetition accumulator using Chan's parallel
/// variance and covariance merge equations.
///
/// Computes the exact same per-bin normalised autocorrelation at lags in
/// `min_lag..=max_lag` and selects the same fundamental repetition period as
/// [`repetition_analysis`], while holding only the last `max_lag` magnitude
/// frames and per-`(bin, lag)` running statistics regardless of total track
/// duration.
pub struct StreamingRepetitionAccumulator {
    bins: usize,
    min_lag: usize,
    max_lag: usize,
    num_lags: usize,
    total_frames: u64,
    /// Per-bin running mean of magnitude across all frames seen so far.
    mean: Vec<f64>,
    /// Per-bin running sum of squared deviations `sum (x - mean)^2`.
    m2: Vec<f64>,
    /// Per-lag pair count (shared across all bins).
    lag_counts: Vec<u64>,
    /// Per-`(bin, lag_idx)` running mean of `x[f]` for `f < F - lag`.
    mean_a: Vec<f64>,
    /// Per-`(bin, lag_idx)` running mean of `x[f + lag]` for `f < F - lag`.
    mean_b: Vec<f64>,
    /// Per-`(bin, lag_idx)` running centred cross-product
    /// `sum (x[f] - mean_a) * (x[f + lag] - mean_b)`.
    cov: Vec<f64>,
    /// Ring buffer of the previous `max_lag` magnitude frames.
    history: VecDeque<Vec<f64>>,
}

impl StreamingRepetitionAccumulator {
    /// Peak resident bytes held by one [`StreamingRepetitionAccumulator`]
    /// covering `total_frames` STFT frames, `bins` frequency bins, and lags
    /// `min_lag..=max_lag`.
    pub fn estimated_bytes(
        total_frames: usize,
        bins: usize,
        min_lag: usize,
        max_lag: usize,
    ) -> u64 {
        if total_frames < 8 || bins == 0 || max_lag == 0 {
            return 0;
        }
        let min_l = min_lag.max(1);
        let max_l = max_lag.min(total_frames / 2);
        if min_l > max_l {
            return 0;
        }
        let num_lags = (max_l - min_l + 1) as u64;
        let bins_u64 = bins as u64;
        let history = (max_l as u64).saturating_mul(bins_u64.saturating_mul(8).saturating_add(24));
        let mean_m2 = bins_u64.saturating_mul(16);
        let tables = bins_u64.saturating_mul(num_lags).saturating_mul(24);
        let finish_rows = bins_u64.saturating_mul(num_lags).saturating_mul(4);
        history
            .saturating_add(mean_m2)
            .saturating_add(tables)
            .saturating_add(finish_rows)
    }

    /// Create an accumulator for a stream of `total_frames` STFT frames.
    pub fn new(total_frames: usize, bins: usize, min_lag: usize, max_lag: usize) -> Self {
        let min_l = min_lag.max(1);
        let max_l = if total_frames < 8 || bins == 0 || max_lag == 0 {
            0
        } else {
            max_lag.min(total_frames / 2)
        };
        if max_l == 0 || min_l > max_l {
            return Self {
                bins,
                min_lag: min_l,
                max_lag: 0,
                num_lags: 0,
                total_frames: 0,
                mean: Vec::new(),
                m2: Vec::new(),
                lag_counts: Vec::new(),
                mean_a: Vec::new(),
                mean_b: Vec::new(),
                cov: Vec::new(),
                history: VecDeque::new(),
            };
        }
        let num_lags = max_l - min_l + 1;
        let table_len = bins.saturating_mul(num_lags);
        Self {
            bins,
            min_lag: min_l,
            max_lag: max_l,
            num_lags,
            total_frames: 0,
            mean: vec![0.0f64; bins],
            m2: vec![0.0f64; bins],
            lag_counts: vec![0u64; num_lags],
            mean_a: vec![0.0f64; table_len],
            mean_b: vec![0.0f64; table_len],
            cov: vec![0.0f64; table_len],
            history: VecDeque::with_capacity(max_l),
        }
    }

    /// True when the stream is long enough to evaluate at least one lag.
    pub fn is_active(&self) -> bool {
        self.num_lags > 0
    }

    /// Ingest one contiguous chunk of magnitude frames in ascending frame
    /// order, updating all per-bin statistics in parallel across `workers`.
    pub fn push_chunk(&mut self, chunk_mid: &[Vec<f64>], workers: usize) {
        if !self.is_active() || chunk_mid.is_empty() {
            return;
        }
        let chunk_len = chunk_mid.len();
        let bins = self.bins;
        let min_lag = self.min_lag;
        let max_lag = self.max_lag;
        let num_lags = self.num_lags;
        let prev_total = self.total_frames;
        let prev_total_usize = prev_total as usize;
        let history_ref = &self.history;
        let lag_counts_ref = &self.lag_counts;

        let workers = workers.clamp(1, bins);
        let block = ceil_div(bins, workers).max(1);

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut rest_mean = &mut self.mean[..];
            let mut rest_m2 = &mut self.m2[..];
            let mut rest_ma = &mut self.mean_a[..];
            let mut rest_mb = &mut self.mean_b[..];
            let mut rest_cov = &mut self.cov[..];
            let mut start = 0usize;
            while start < bins {
                let end = (start + block).min(bins);
                let b_len = end - start;
                let t_len = b_len * num_lags;
                let (h_mean, t_mean) = rest_mean.split_at_mut(b_len);
                let (h_m2, t_m2) = rest_m2.split_at_mut(b_len);
                let (h_ma, t_ma) = rest_ma.split_at_mut(t_len);
                let (h_mb, t_mb) = rest_mb.split_at_mut(t_len);
                let (h_cov, t_cov) = rest_cov.split_at_mut(t_len);
                rest_mean = t_mean;
                rest_m2 = t_m2;
                rest_ma = t_ma;
                rest_mb = t_mb;
                rest_cov = t_cov;

                handles.push(scope.spawn(move || {
                    let hist_len = history_ref.len();
                    let chunk_f = chunk_len as f64;
                    let inv_chunk = 1.0 / chunk_f;
                    for (offset, b) in (start..end).enumerate() {
                        // 1. Update global (mean, m2) for bin `b`.
                        let mut sum_x = 0.0f64;
                        for row in chunk_mid {
                            sum_x += row[b];
                        }
                        let mu_c = sum_x * inv_chunk;
                        let mut m2_c = 0.0f64;
                        for row in chunk_mid {
                            let d = row[b] - mu_c;
                            m2_c += d * d;
                        }
                        if prev_total == 0 {
                            h_mean[offset] = mu_c;
                            h_m2[offset] = m2_c;
                        } else {
                            let n1 = prev_total as f64;
                            let n2 = chunk_f;
                            let n = n1 + n2;
                            let delta = mu_c - h_mean[offset];
                            h_mean[offset] += delta * (n2 / n);
                            h_m2[offset] += m2_c + delta * delta * (n1 * n2 / n);
                        }

                        // 2. Update per-lag (mean_a, mean_b, cov) for bin `b`.
                        let row_base = offset * num_lags;
                        for lag_idx in 0..num_lags {
                            let lag = min_lag + lag_idx;
                            let idx_start = lag.saturating_sub(prev_total_usize);
                            if idx_start >= chunk_len {
                                continue;
                            }
                            let pairs = chunk_len - idx_start;
                            let pairs_f = pairs as f64;
                            let inv_pairs = 1.0 / pairs_f;

                            let mut sum_a = 0.0f64;
                            let mut sum_b = 0.0f64;
                            for idx in idx_start..chunk_len {
                                let a = if idx >= lag {
                                    chunk_mid[idx - lag][b]
                                } else {
                                    history_ref[hist_len - (lag - idx)][b]
                                };
                                let c = chunk_mid[idx][b];
                                sum_a += a;
                                sum_b += c;
                            }
                            let ma_c = sum_a * inv_pairs;
                            let mb_c = sum_b * inv_pairs;
                            let mut cov_c = 0.0f64;
                            for idx in idx_start..chunk_len {
                                let a = if idx >= lag {
                                    chunk_mid[idx - lag][b]
                                } else {
                                    history_ref[hist_len - (lag - idx)][b]
                                };
                                let c = chunk_mid[idx][b];
                                cov_c += (a - ma_c) * (c - mb_c);
                            }

                            let slot = row_base + lag_idx;
                            let prev_lag_n = lag_counts_ref[lag_idx];
                            if prev_lag_n == 0 {
                                h_ma[slot] = ma_c;
                                h_mb[slot] = mb_c;
                                h_cov[slot] = cov_c;
                            } else {
                                let n1 = prev_lag_n as f64;
                                let n2 = pairs_f;
                                let n = n1 + n2;
                                let da = ma_c - h_ma[slot];
                                let db = mb_c - h_mb[slot];
                                h_ma[slot] += da * (n2 / n);
                                h_mb[slot] += db * (n2 / n);
                                h_cov[slot] += cov_c + da * db * (n1 * n2 / n);
                            }
                        }
                    }
                }));
                start = end;
            }
            for handle in handles {
                let _ = handle.join();
            }
        });

        // Advance per-lag pair counts and total frame count.
        for lag_idx in 0..num_lags {
            let lag = min_lag + lag_idx;
            let idx_start = lag.saturating_sub(prev_total_usize);
            if idx_start < chunk_len {
                self.lag_counts[lag_idx] += (chunk_len - idx_start) as u64;
            }
        }
        self.total_frames += chunk_len as u64;

        // Retain only the trailing `max_lag` magnitude frames in `history`.
        if chunk_len >= max_lag {
            self.history.clear();
            for row in &chunk_mid[chunk_len - max_lag..] {
                self.history.push_back(row.clone());
            }
        } else {
            let overflow = (self.history.len() + chunk_len).saturating_sub(max_lag);
            for _ in 0..overflow {
                self.history.pop_front();
            }
            for row in chunk_mid {
                self.history.push_back(row.clone());
            }
        }
    }

    /// Finalise all per-bin correlations and return `(fundamental_lag, sim)`,
    /// matching [`repetition_analysis`].
    pub fn finish(self) -> (usize, Vec<f32>) {
        if !self.is_active() || self.total_frames < 8 || self.bins == 0 {
            return (0, vec![0.0f32; self.bins]);
        }
        let bins = self.bins;
        let min_lag = self.min_lag;
        let num_lags = self.num_lags;
        let inv_frames = 1.0 / (self.total_frames as f64);

        let mut rows = vec![0.0f32; bins * num_lags];
        let mut lag_totals = vec![0.0f64; num_lags];

        for b in 0..bins {
            let ss = self.m2[b];
            if !(ss > 1.0e-12) {
                continue;
            }
            let scale = 1.0 / (ss * inv_frames).sqrt();
            let scale_sq = scale * scale;
            let mu = self.mean[b];
            let base = b * num_lags;
            for lag_idx in 0..num_lags {
                let span = self.lag_counts[lag_idx];
                if span == 0 {
                    continue;
                }
                let span_f = span as f64;
                let slot = base + lag_idx;
                let centered =
                    self.cov[slot] + span_f * (self.mean_a[slot] - mu) * (self.mean_b[slot] - mu);
                let corr = ((centered * scale_sq) / span_f).clamp(-1.0, 1.0) as f32;
                rows[slot] = corr;
                lag_totals[lag_idx] += f64::from(corr);
            }
        }

        let mut best_lag_idx: Option<usize> = None;
        let mut best_total = 0.0f64;
        for lag_idx in 0..num_lags {
            if lag_totals[lag_idx] > best_total {
                best_total = lag_totals[lag_idx];
                best_lag_idx = Some(lag_idx);
            }
        }
        let Some(best_idx) = best_lag_idx else {
            return (0, vec![0.0f32; bins]);
        };
        if best_total < 0.08 * (bins as f64) {
            return (0, vec![0.0f32; bins]);
        }
        let threshold = 0.90 * best_total;
        let mut fundamental_idx = best_idx;
        for lag_idx in 0..num_lags {
            let value = lag_totals[lag_idx];
            if value < threshold {
                continue;
            }
            let left_ok = lag_idx == 0 || value >= lag_totals[lag_idx - 1];
            let right_ok = lag_idx + 1 == num_lags || value >= lag_totals[lag_idx + 1];
            if left_ok && right_ok {
                fundamental_idx = lag_idx;
                break;
            }
        }
        let fundamental_lag = min_lag + fundamental_idx;
        let mut sim = Vec::with_capacity(bins);
        for b in 0..bins {
            sim.push(rows[b * num_lags + fundamental_idx].clamp(0.0, 1.0));
        }
        (fundamental_lag, sim)
    }
}

/// In-place iterative radix-2 Cooley-Tukey transform.
///
/// The length must be a power of two and greater than one; a length of one is
/// the identity. The twiddle factors are carried as a running rotation so no
/// table is built and no trigonometric call lands inside the inner loop.
pub fn fft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    if n <= 1 {
        return;
    }
    debug_assert!(n.is_power_of_two());

    let mut j = 0usize;
    for i in 0..n {
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
        let mut k = n >> 1;
        while k != 0 && j & k != 0 {
            j ^= k;
            k >>= 1;
        }
        j ^= k;
    }

    let mut len = 2usize;
    while len <= n {
        let angle = -std::f64::consts::TAU / (len as f64);
        let (step_re, step_im) = (angle.cos(), angle.sin());
        let half = len / 2;
        let mut start = 0usize;
        while start < n {
            let mut cur_re = 1.0f64;
            let mut cur_im = 0.0f64;
            for k in 0..half {
                let a = start + k;
                let b = a + half;
                let t_re = cur_re * re[b] - cur_im * im[b];
                let t_im = cur_re * im[b] + cur_im * re[b];
                re[b] = re[a] - t_re;
                im[b] = im[a] - t_im;
                re[a] += t_re;
                im[a] += t_im;
                let next_re = cur_re * step_re - cur_im * step_im;
                cur_im = cur_re * step_im + cur_im * step_re;
                cur_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
}

/// In-place inverse transform: conjugate, transform, conjugate, and scale.
pub fn ifft_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    for value in im.iter_mut() {
        *value = -*value;
    }
    fft_in_place(re, im);
    let scale = 1.0 / (n as f64);
    for (r, i) in re.iter_mut().zip(im.iter_mut()) {
        *r *= scale;
        *i = -*i * scale;
    }
}

/// Forward transform of any length, returning the full complex result.
pub fn transform(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    if n > 1 && n.is_power_of_two() {
        let mut r = re.to_vec();
        let mut i = im.to_vec();
        fft_in_place(&mut r, &mut i);
        return (r, i);
    }
    bluestein(re, im)
}

/// Forward transform of any length, in place.
///
/// A power-of-two length takes the radix-2 path directly; every other length
/// is transformed by the chirp path and written back over the input.
pub fn transform_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    if n > 1 && n.is_power_of_two() {
        fft_in_place(re, im);
        return;
    }
    let (out_re, out_im) = bluestein(re, im);
    re.copy_from_slice(&out_re);
    im.copy_from_slice(&out_im);
}

/// Inverse transform of any length.
pub fn inverse_transform(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    if n > 1 && n.is_power_of_two() {
        let mut r = re.to_vec();
        let mut i = im.to_vec();
        ifft_in_place(&mut r, &mut i);
        return (r, i);
    }
    let r = re.to_vec();
    let mut i = im.to_vec();
    for value in i.iter_mut() {
        *value = -*value;
    }
    let (br, bi) = bluestein(&r, &i);
    let scale = 1.0 / (n as f64);
    (
        br.into_iter().map(|v| v * scale).collect(),
        bi.into_iter().map(|v| -v * scale).collect(),
    )
}

/// Inverse transform of any length, in place.
///
/// A power-of-two length takes the radix-2 path directly; every other length
/// uses Bluestein's chirp path and writes the scaled result back into `re`
/// and `im`.
pub fn inverse_transform_in_place(re: &mut [f64], im: &mut [f64]) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    if n <= 1 {
        return;
    }
    if n.is_power_of_two() {
        ifft_in_place(re, im);
        return;
    }
    for value in im.iter_mut() {
        *value = -*value;
    }
    let (br, bi) = bluestein(re, im);
    let scale = 1.0 / (n as f64);
    for ((dst_r, dst_i), (src_r, src_i)) in re
        .iter_mut()
        .zip(im.iter_mut())
        .zip(br.into_iter().zip(bi.into_iter()))
    {
        *dst_r = src_r * scale;
        *dst_i = -src_i * scale;
    }
}

/// Bluestein's chirp transform for a length that is not a power of two.
///
/// `X[k]` is rewritten as a linear convolution of the input against a chirp
/// and a conjugate chirp, which a power-of-two transform of length at least
/// `2n` evaluates. The chirp angles are reduced modulo `2n` before the
/// cosine so a long frame keeps full precision.
fn bluestein(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
    let n = re.len();
    if n <= 1 {
        return (re.to_vec(), im.to_vec());
    }
    let m = next_power_of_two(2 * n);

    let mut chirp_re = vec![0.0f64; n];
    let mut chirp_im = vec![0.0f64; n];
    for k in 0..n {
        let square = ((k as u128 * k as u128) % (2 * n as u128)) as f64;
        let angle = -PI * square / (n as f64);
        chirp_re[k] = angle.cos();
        chirp_im[k] = angle.sin();
    }

    let mut a_re = vec![0.0f64; m];
    let mut a_im = vec![0.0f64; m];
    for k in 0..n {
        a_re[k] = re[k] * chirp_re[k] - im[k] * chirp_im[k];
        a_im[k] = re[k] * chirp_im[k] + im[k] * chirp_re[k];
    }

    // The convolution kernel is the conjugate chirp, laid out so that the
    // negative-time half lands at the top of the circular buffer.
    let mut c_re = vec![0.0f64; m];
    let mut c_im = vec![0.0f64; m];
    for k in 0..n {
        c_re[k] = chirp_re[k];
        c_im[k] = -chirp_im[k];
        let mirror = m - k;
        if mirror < m && mirror != k {
            c_re[mirror] = chirp_re[k];
            c_im[mirror] = -chirp_im[k];
        }
    }

    fft_in_place(&mut a_re, &mut a_im);
    fft_in_place(&mut c_re, &mut c_im);
    for i in 0..m {
        let (ar, ai, cr, ci) = (a_re[i], a_im[i], c_re[i], c_im[i]);
        a_re[i] = ar * cr - ai * ci;
        a_im[i] = ar * ci + ai * cr;
    }
    ifft_in_place(&mut a_re, &mut a_im);

    let mut out_re = vec![0.0f64; n];
    let mut out_im = vec![0.0f64; n];
    for k in 0..n {
        out_re[k] = chirp_re[k] * a_re[k] - chirp_im[k] * a_im[k];
        out_im[k] = chirp_re[k] * a_im[k] + chirp_im[k] * a_re[k];
    }
    (out_re, out_im)
}

/// The median of a sliding window over one series.
///
/// The window is `width` samples wide and is truncated at both ends, so a
/// short series is median-filtered by the samples that exist rather than by
/// a padded edge. Every output is the middle sample of its window's sorted
/// contents, which makes the result a true median and not an approximation.
pub fn sliding_median(series: &[f64], width: usize) -> Vec<f64> {
    let n = series.len();
    if n == 0 {
        return Vec::new();
    }
    let width = (width.max(1) | 1).min(2 * n - 1);
    let half = width / 2;
    let mut window: Vec<f64> = Vec::with_capacity(width.min(n) + 1);
    let mut result = Vec::with_capacity(n);
    let mut inserted = 0usize;
    let mut removed = 0usize;
    for i in 0..n {
        let lo = i.saturating_sub(half);
        let hi = (i + half).min(n - 1);
        while inserted <= hi {
            let value = series[inserted];
            let position = window.partition_point(|existing| *existing < value);
            window.insert(position, value);
            inserted += 1;
        }
        while removed < lo {
            let value = series[removed];
            // The window is sorted, so the first entry not below the value is
            // an entry equal to it; f64 carries no Ord to search with.
            let position = window.partition_point(|existing| *existing < value);
            window.remove(position);
            removed += 1;
        }
        result.push(window[window.len() / 2]);
    }
    result
}

/// One analysed signal: the positive-frequency spectrum of every frame.
///
/// The spectra are stored frame-major, `frame * bins + bin`, and the window
/// travels with them so synthesis and analysis are guaranteed to agree.
///
/// # Reconstruction invariant
///
/// The analysed signal is zero-padded by `pad = fft_size - hop_size` samples
/// before sample zero and extended past the end so every sample of the real
/// signal `[pad .. pad + source_frames)` is covered by a complete periodic set
/// of overlapping analysis/synthesis windows. No real sample ever sits under a
/// truncated window edge, and overlap-add synthesis is strictly linear in the
/// masks: a partition of masks summing to one at every time-frequency bin
/// reconstructs the source sample-for-sample across the entire signal up to
/// floating-point rounding.
pub struct Spectrogram {
    /// The transform length one frame covers.
    pub fft_size: usize,
    /// The step between the starts of two frames.
    pub hop_size: usize,
    /// Leading zero padding prepended before source sample zero, in samples.
    pub pad: usize,
    /// Number of real source samples analysed, before padding.
    pub source_frames: usize,
    /// How many frames the padded signal was cut into.
    pub frames: usize,
    /// How many positive-frequency bins one frame carries.
    pub bins: usize,
    /// The window every frame was analysed with and every frame is
    /// synthesised with.
    pub window: Vec<f64>,
    /// The real part of every stored bin.
    pub re: Vec<f64>,
    /// The imaginary part of every stored bin.
    pub im: Vec<f64>,
}

impl Spectrogram {
    /// Analyse one channel of samples.
    ///
    /// The signal is padded by `fft_size - hop_size` zeros on the left and
    /// extended on the right so every sample of the input is covered by a full
    /// set of overlapping windows. `workers` bounds how many frames are
    /// analysed at once; the result does not depend on it.
    pub fn analyse(samples: &[f32], plan: &StftPlan, workers: usize) -> Spectrogram {
        Self::analyse_channel(samples, 0, 1, plan, workers)
    }

    /// Analyse one channel directly from an interleaved sample buffer without
    /// allocating an intermediate de-interleaved copy.
    pub fn analyse_channel(
        interleaved: &[f32],
        channel: usize,
        channels: usize,
        plan: &StftPlan,
        workers: usize,
    ) -> Spectrogram {
        let channels = channels.max(1);
        let sample_frames = interleaved.len() / channels;
        let n = plan.fft_size;
        let hop = plan.hop_size.max(1);
        let pad = n.saturating_sub(hop);
        let frames = padded_stft_frames(sample_frames, n, hop);
        let bins = n / 2 + 1;
        let window = window_samples(plan.window, plan.kaiser_beta, n);
        // Every worker reads the same window; the reference travels with the
        // closure instead of the vector it points at.
        let window = &window;

        let mut re = vec![0.0f64; frames * bins];
        let mut im = vec![0.0f64; frames * bins];
        let workers = workers.clamp(1, frames.max(1));
        let block = ceil_div(frames, workers).max(1);

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(workers);
            let mut rest_re = &mut re[..];
            let mut rest_im = &mut im[..];
            let mut start = 0usize;
            while start < frames {
                let end = (start + block).min(frames);
                let len = (end - start) * bins;
                let (head_re, tail_re) = rest_re.split_at_mut(len);
                let (head_im, tail_im) = rest_im.split_at_mut(len);
                rest_re = tail_re;
                rest_im = tail_im;
                handles.push(scope.spawn(move || {
                    let mut buf_re = vec![0.0f64; n];
                    let mut buf_im = vec![0.0f64; n];
                    for (offset, f) in (start..end).enumerate() {
                        let base = f * hop;
                        for j in 0..n {
                            let padded_idx = base + j;
                            buf_re[j] =
                                if padded_idx >= pad && padded_idx < pad + sample_frames {
                                    let sample = padded_idx - pad;
                                    window[j]
                                        * f64::from(interleaved[sample * channels + channel])
                                } else {
                                    0.0
                                };
                            buf_im[j] = 0.0;
                        }
                        transform_in_place(&mut buf_re, &mut buf_im);
                        let row = offset * bins;
                        for b in 0..bins {
                            head_re[row + b] = buf_re[b];
                            head_im[row + b] = buf_im[b];
                        }
                    }
                }));
                start = end;
            }
            for handle in handles {
                let _ = handle.join();
            }
        });

        Spectrogram {
            fft_size: n,
            hop_size: hop,
            pad,
            source_frames: sample_frames,
            frames,
            bins,
            window: window.clone(),
            re,
            im,
        }
    }

    /// The magnitude of one stored bin.
    pub fn magnitude(&self, frame: usize, bin: usize) -> f64 {
        let row = frame * self.bins + bin;
        (self.re[row] * self.re[row] + self.im[row] * self.im[row]).sqrt()
    }

    /// The length synthesis produces: every frame's window tail included.
    pub fn synthesis_length(&self) -> usize {
        (self.frames.saturating_sub(1)) * self.hop_size + self.fft_size
    }

    /// Re-synthesise one bounded wave `[wave_start..wave_end)` of STFT frames
    /// under `gain`, streaming each worker's completed sample slice to `sink`
    /// in ascending sample order.
    pub fn resynth_wave<G, F>(
        &self,
        gain: G,
        wave_start: usize,
        wave_end: usize,
        workers: usize,
        mut sink: F,
    ) where
        G: Fn(usize, usize) -> f64 + Send + Sync,
        F: FnMut(usize, &[f64]),
    {
        let n = self.fft_size;
        let hop = self.hop_size;
        let frames = self.frames;
        let bins = self.bins;
        let total = self.synthesis_length();
        let wave_end = wave_end.min(frames);
        if wave_start >= wave_end {
            return;
        }
        // A frame can reach `fft_size - hop_size` samples past its own start,
        // so the frames before a block that still touch it are counted here.
        let halo = ceil_div(n, hop).max(1);
        let wave_frames = wave_end - wave_start;
        let wave_workers = workers.clamp(1, wave_frames.max(1));
        let block = ceil_div(wave_frames, wave_workers).max(1);
        let gain = &gain;

        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(wave_workers);
            let mut start = wave_start;
            while start < wave_end {
                let end = (start + block).min(wave_end);
                let out_start = start * hop;
                let out_end = if end == frames { total } else { end * hop };
                handles.push(scope.spawn(move || {
                    let len = out_end - out_start;
                    let mut local = vec![0.0f64; len];
                    let mut energy = vec![0.0f64; len];
                    let first = start.saturating_sub(halo - 1);
                    let mut buf_re = vec![0.0f64; n];
                    let mut buf_im = vec![0.0f64; n];
                    let half = n / 2;
                    for f in first..end {
                        let row = f * bins;
                        for b in 0..bins {
                            let g = gain(f, b);
                            buf_re[b] = self.re[row + b] * g;
                            buf_im[b] = self.im[row + b] * g;
                        }
                        for b in 1..=half {
                            buf_re[n - b] = buf_re[b];
                            buf_im[n - b] = -buf_im[b];
                        }
                        inverse_transform_in_place(&mut buf_re, &mut buf_im);
                        let base = f * hop;
                        let lo = out_start.saturating_sub(base);
                        if lo >= n {
                            continue;
                        }
                        let hi = (out_end - base).min(n);
                        for j in lo..hi {
                            let index = base + j - out_start;
                            local[index] += self.window[j] * buf_re[j];
                            energy[index] += self.window[j] * self.window[j];
                        }
                    }
                    for index in 0..len {
                        local[index] /= energy[index].max(1.0e-8);
                    }
                    (out_start, local)
                }));
                start = end;
            }
            for handle in handles {
                if let Ok((out_start, local)) = handle.join() {
                    sink(out_start, &local);
                }
            }
        });
    }

    /// Re-synthesise the signal under one per-bin gain in bounded waves of
    /// `chunk_frames` STFT frames, streaming each completed sample slice to
    /// `sink` in ascending sample order so peak synthesis scratch stays
    /// bounded regardless of total track duration.
    pub fn resynth_chunked<G, F>(
        &self,
        gain: G,
        workers: usize,
        chunk_frames: usize,
        mut sink: F,
    ) where
        G: Fn(usize, usize) -> f64 + Send + Sync,
        F: FnMut(usize, &[f64]),
    {
        let frames = self.frames;
        let wave_size = chunk_frames.max(1);
        let mut wave_start = 0usize;
        while wave_start < frames {
            let wave_end = (wave_start + wave_size).min(frames);
            self.resynth_wave(&gain, wave_start, wave_end, workers, &mut sink);
            wave_start = wave_end;
        }
    }

    /// Re-synthesise the signal under one per-bin gain.
    ///
    /// `gain(frame, bin)` returns the linear gain that frame and bin carry.
    /// The output is divided by the window energy that landed on each sample,
    /// so an all-one gain returns the analysed signal and a gain that passes
    /// one band returns that band at its own level. `workers` bounds how many
    /// output ranges are built at once; the result does not depend on it.
    pub fn resynth<G>(&self, gain: G, workers: usize) -> Vec<f64>
    where
        G: Fn(usize, usize) -> f64 + Send + Sync,
    {
        let total = self.synthesis_length();
        let mut out = vec![0.0f64; total];
        let chunk_frames = workers.max(1).saturating_mul(32);
        self.resynth_chunked(gain, workers, chunk_frames, |out_start, local| {
            out[out_start..out_start + local.len()].copy_from_slice(local);
        });
        out
    }
}

/// The analysis settings one separation runs with, already validated.
#[derive(Debug, Clone)]
pub struct StftPlan {
    /// The transform length one frame covers.
    pub fft_size: usize,
    /// The step between the starts of two frames.
    pub hop_size: usize,
    /// The window family every frame uses.
    pub window: WindowKind,
    /// The shape parameter of the Kaiser window.
    pub kaiser_beta: f64,
}
