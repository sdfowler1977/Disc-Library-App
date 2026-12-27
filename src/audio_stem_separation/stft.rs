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
pub struct Spectrogram {
    /// The transform length one frame covers.
    pub fft_size: usize,
    /// The step between the starts of two frames.
    pub hop_size: usize,
    /// How many frames the signal was cut into.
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
    /// Frames that reach past the end of the signal are zero-padded, so every
    /// sample of the signal is covered by at least one frame and synthesis can
    /// return the whole signal. `workers` bounds how many frames are analysed
    /// at once; the result does not depend on it.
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
        let hop = plan.hop_size;
        let frames = if sample_frames == 0 {
            1
        } else {
            ceil_div(sample_frames, hop).max(1)
        };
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
                            let sample = base + j;
                            buf_re[j] = if sample < sample_frames {
                                window[j] * f64::from(interleaved[sample * channels + channel])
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
                        local[index] /= energy[index].max(f64::MIN_POSITIVE);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn direct_dft(re: &[f64], im: &[f64]) -> (Vec<f64>, Vec<f64>) {
        let n = re.len();
        let mut out_re = vec![0.0f64; n];
        let mut out_im = vec![0.0f64; n];
        for k in 0..n {
            let mut sr = 0.0;
            let mut si = 0.0;
            for t in 0..n {
                let angle = -std::f64::consts::TAU * (k as f64) * (t as f64) / (n as f64);
                let (cr, ci) = (angle.cos(), angle.sin());
                sr += re[t] * cr - im[t] * ci;
                si += re[t] * ci + im[t] * cr;
            }
            out_re[k] = sr;
            out_im[k] = si;
        }
        (out_re, out_im)
    }

    #[test]
    fn fft_matches_the_direct_transform_for_powers_of_two() {
        for n in [2usize, 4, 8, 64, 1024] {
            let re: Vec<f64> = (0..n).map(|i| ((i * 37) % 251) as f64 - 125.0).collect();
            let im: Vec<f64> = (0..n).map(|i| ((i * 91) % 199) as f64 - 99.0).collect();
            let (got_re, got_im) = transform(&re, &im);
            let (want_re, want_im) = direct_dft(&re, &im);
            for k in 0..n {
                assert!((got_re[k] - want_re[k]).abs() < 1e-6, "n={n} k={k}");
                assert!((got_im[k] - want_im[k]).abs() < 1e-6, "n={n} k={k}");
            }
        }
    }

    #[test]
    fn bluestein_matches_the_direct_transform_for_other_lengths() {
        for n in [3usize, 5, 7, 15, 33, 100] {
            let re: Vec<f64> = (0..n).map(|i| ((i * 53) % 211) as f64 - 105.0).collect();
            let im: Vec<f64> = (0..n).map(|i| ((i * 29) % 181) as f64 - 90.0).collect();
            let (got_re, got_im) = transform(&re, &im);
            let (want_re, want_im) = direct_dft(&re, &im);
            for k in 0..n {
                let scale = (n as f64).sqrt();
                assert!(
                    (got_re[k] - want_re[k]).abs() < 1e-6 * scale,
                    "n={n} k={k}: {} vs {}",
                    got_re[k],
                    want_re[k]
                );
                assert!(
                    (got_im[k] - want_im[k]).abs() < 1e-6 * scale,
                    "n={n} k={k}"
                );
            }
        }
    }

    #[test]
    fn transform_round_trips_through_the_inverse() {
        let n = 256usize;
        let re: Vec<f64> = (0..n).map(|i| (i as f64 * 0.37).sin()).collect();
        let im = vec![0.0f64; n];
        let (fr, fi) = transform(&re, &im);
        let (br, bi) = inverse_transform(&fr, &fi);
        for k in 0..n {
            assert!((br[k] - re[k]).abs() < 1e-9);
            assert!(bi[k].abs() < 1e-9);
        }
    }

    #[test]
    fn sliding_median_returns_the_window_median_at_every_position() {
        let series = [5.0, 1.0, 4.0, 2.0, 3.0, 0.0, 6.0];
        let got = sliding_median(&series, 3);
        // Windows are truncated at the ends, so the first and last outputs
        // are the medians of the samples that exist; an even-count window
        // takes its upper middle sample.
        assert_eq!(got[0], 5.0);
        assert_eq!(got[2], 2.0);
        assert_eq!(got[3], 3.0);
        assert_eq!(got.len(), series.len());

        let constant = [2.5; 16];
        assert!(sliding_median(&constant, 7).iter().all(|v| *v == 2.5));
        assert!(sliding_median(&[1.0], 9).iter().all(|v| *v == 1.0));
    }

    #[test]
    fn window_kinds_are_periodic_and_positive() {
        for choice in WINDOW_CHOICES {
            let kind = WindowKind::from_option(choice).unwrap();
            let window = window_samples(kind, 8.0, 512);
            assert_eq!(window.len(), 512);
            assert!(window.iter().all(|v| v.is_finite()));
            if kind != WindowKind::Rectangular {
                assert!(
                    window.iter().all(|v| *v >= 0.0),
                    "{choice} went negative"
                );
            }
        }
        assert!(WindowKind::from_option("nope").is_err());
    }

    #[test]
    fn kaiser_window_remains_finite_and_bounded_for_large_beta() {
        for beta in [0.0, 8.0, 20.0, 100.0, 250.0, 1_000.0, 10_000.0] {
            let window = window_samples(WindowKind::Kaiser, beta, 512);
            assert_eq!(window.len(), 512);
            assert!(
                window.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0 + 1e-12),
                "kaiser beta={beta} produced out-of-range sample"
            );
            assert!(
                (window[256] - 1.0).abs() < 1e-12,
                "kaiser beta={beta} center sample was {}",
                window[256]
            );
        }
    }

    #[test]
    fn an_all_one_gain_returns_the_analysed_signal() {
        let rate = 8_000u32;
        let frames = 4_096usize;
        let samples: Vec<f32> = (0..frames)
            .map(|i| (std::f64::consts::TAU * 220.0 * (i as f64) / (rate as f64)).sin() as f32)
            .collect();
        let plan = StftPlan {
            fft_size: 256,
            hop_size: 64,
            window: WindowKind::Hann,
            kaiser_beta: 0.0,
        };
        let spectrogram = Spectrogram::analyse(&samples, &plan, 2);
        let rebuilt = spectrogram.resynth(|_, _| 1.0, 2);
        let start = plan.fft_size;
        let end = (samples.len() - plan.fft_size).min(rebuilt.len());
        for i in start..end {
            assert!(
                (rebuilt[i] - f64::from(samples[i])).abs() < 1e-6,
                "sample {i}: {} vs {}",
                rebuilt[i],
                samples[i]
            );
        }
    }
}