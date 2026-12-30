//! Channel-linked hybrid time-scale modification.
//!
//! Pitch-preserving playback separates sustained harmonic content from
//! broadband percussive content using channel-linked STFT median filtering
//! (HPSS). The harmonic layer is stretched with a channel-coherent identity
//! phase-locked phase vocoder so polyphonic chords keep each partial's exact
//! frequency and stable envelope without WSOLA warble. The percussive layer
//! is stretched with channel-linked WSOLA and explicit transient attack
//! protection so sharp attacks land once on the scaled sample clock without
//! pre-echo smearing. Setting either HPSS filter span to zero runs pure
//! channel-linked WSOLA with transient protection.
use super::{check_cancel, R};
use crate::media_pipeline::compute::ConversionSchedule;
use std::f64::consts::{PI, TAU};
use std::sync::atomic::AtomicBool;

#[derive(Clone, Copy, Debug)]
pub(super) struct Stretch {
    pub tempo: f64,
    pub preserve_pitch: bool,
    pub preserve_transients: bool,
    pub window_ms: f64,
    pub search_ms: f64,
    pub transient_ms: f64,
    pub transient_threshold: f64,
    pub harmonic_filter_ms: f64,
    pub percussive_filter_hz: f64,
    pub sinc_lobes: usize,
}

pub(super) fn frames(input: usize, tempo: f64) -> R<usize> {
    let count = (input as f64 / tempo).round();
    if !tempo.is_finite() || tempo <= 0.0 || count < 1.0 || count >= usize::MAX as f64 {
        return Err("Tempo must yield at least one addressable sample frame".into());
    }
    Ok(count as usize)
}

fn buffer<T: Default + Clone>(len: usize) -> R<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(len)
        .map_err(|_| "Insufficient memory for tempo processing")?;
    v.resize(len, T::default());
    Ok(v)
}

fn wrap_pi(angle: f64) -> f64 {
    let mut a = (angle + PI).rem_euclid(TAU) - PI;
    if a <= -PI {
        a += TAU;
    }
    a
}

fn nearest_pow2(target: usize, min_size: usize, max_size: usize) -> usize {
    let clamped = target.clamp(min_size, max_size.max(min_size));
    let hi = clamped.next_power_of_two().min(max_size.max(min_size));
    let lo = (hi / 2).max(min_size);
    if lo == hi {
        return hi;
    }
    if (clamped as f64) * (clamped as f64) >= (lo as f64) * (hi as f64) {
        hi
    } else {
        lo
    }
}

fn median_in_place(values: &mut [f64]) -> f64 {
    let mid = values.len() / 2;
    let (_, median, _) = values.select_nth_unstable_by(mid, |a, b| a.total_cmp(b));
    *median
}

struct FftPlan {
    size: usize,
    bitrev: Vec<usize>,
    twiddles: Vec<(f64, f64)>,
    window: Vec<f64>,
}

impl FftPlan {
    fn new(size: usize) -> R<Self> {
        debug_assert!(size.is_power_of_two() && size >= 4);
        let bits = size.trailing_zeros();
        let mut bitrev = buffer::<usize>(size)?;
        for (i, slot) in bitrev.iter_mut().enumerate() {
            *slot = i.reverse_bits() >> (usize::BITS - bits);
        }
        let half = size / 2;
        let mut twiddles = buffer::<(f64, f64)>(half)?;
        for (k, slot) in twiddles.iter_mut().enumerate() {
            let angle = -TAU * k as f64 / size as f64;
            *slot = (angle.cos(), angle.sin());
        }
        let mut window = buffer::<f64>(size)?;
        for (m, slot) in window.iter_mut().enumerate() {
            *slot = 0.5 - 0.5 * (TAU * m as f64 / size as f64).cos();
        }
        Ok(Self {
            size,
            bitrev,
            twiddles,
            window,
        })
    }

    fn forward(&self, re: &mut [f64], im: &mut [f64]) {
        let n = self.size;
        for i in 0..n {
            let j = self.bitrev[i];
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2;
        while len <= n {
            let half = len / 2;
            let step = n / len;
            let mut start = 0;
            while start < n {
                for j in 0..half {
                    let (wr, wi) = self.twiddles[j * step];
                    let u = start + j;
                    let v = u + half;
                    let tr = re[v] * wr - im[v] * wi;
                    let ti = re[v] * wi + im[v] * wr;
                    re[v] = re[u] - tr;
                    im[v] = im[u] - ti;
                    re[u] += tr;
                    im[u] += ti;
                }
                start += len;
            }
            len <<= 1;
        }
    }

    fn inverse(&self, re: &mut [f64], im: &mut [f64]) {
        for v in im.iter_mut() {
            *v = -*v;
        }
        self.forward(re, im);
        let inv_n = 1.0 / self.size as f64;
        for r in re.iter_mut() {
            *r *= inv_n;
        }
        for v in im.iter_mut() {
            *v = -*v * inv_n;
        }
    }

    fn extract_channel(
        &self,
        input: &Signal<'_>,
        start: isize,
        ch: usize,
        re: &mut [f64],
        im: &mut [f64],
    ) {
        let total = input.frames();
        let channels = input.channels;
        for m in 0..self.size {
            let idx = start + m as isize;
            re[m] = if idx >= 0 && (idx as usize) < total {
                input.data[idx as usize * channels + ch] * self.window[m]
            } else {
                0.0
            };
            im[m] = 0.0;
        }
    }
}

struct Signal<'a> {
    data: &'a [f64],
    channels: usize,
    rate: u32,
}

impl Signal<'_> {
    fn frames(&self) -> usize {
        self.data.len() / self.channels
    }

    fn samples(&self, ms: f64) -> usize {
        ((ms * f64::from(self.rate) / 1000.0).round() as usize).min(self.frames())
    }

    fn at(&self, frame: usize) -> &[f64] {
        let start = frame * self.channels;
        &self.data[start..start + self.channels]
    }

    fn peak_abs(&self) -> f64 {
        self.data
            .iter()
            .fold(0.0_f64, |acc, &v| acc.max(v.abs()))
    }

    // Correlate the channel vectors directly. Summing down to mono first
    // would make wide stereo or an isolated surround channel disappear.
    fn similarity(&self, a: usize, b: usize, length: usize, stride: usize) -> f64 {
        let mut dot = 0.0;
        let mut aa = 0.0;
        let mut bb = 0.0;
        for i in (0..length).step_by(stride) {
            for (&x, &y) in self.at(a + i).iter().zip(self.at(b + i)) {
                dot += x * y;
                aa += x * x;
                bb += y * y;
            }
        }
        let norm = (aa * bb).sqrt();
        if norm > 0.0 {
            dot / norm
        } else {
            0.0
        }
    }

    fn placements(
        &self,
        opts: Stretch,
        hop: usize,
        output: usize,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<Vec<usize>> {
        let mut plan = buffer::<usize>(output.div_ceil(hop))?;
        let last = self.frames() - 2 * hop;
        let radius = self.samples(opts.search_ms);
        // Coarse search at a speech-band rate, then refine at sample accuracy.
        let step = (self.rate as usize / 8_000).max(1);
        for i in 1..plan.len() {
            check_cancel(cancel)?;
            let center = ((i * hop + hop) as f64 * opts.tempo).round() as usize;
            let nominal = center.saturating_sub(hop).min(last);
            let reference = plan[i - 1] + hop;
            let lo = nominal.saturating_sub(radius);
            let hi = nominal.saturating_add(radius).min(last);
            let score = |b: usize, stride| {
                let distance = nominal.abs_diff(b) as f64 / radius.max(1) as f64;
                self.similarity(reference, b, hop, stride) - distance * distance * 0.01
            };
            let mut best = nominal;
            let mut merit = score(best, step);
            // Placements depend on their predecessors. The correlations
            // within one placement do not. Reduce contiguous ranges in
            // order so ties always select the same source frame.
            let candidates = (hi - lo) / step + 1;
            let parts = pool.workers.min(candidates);
            let ranges = pool.ordered(parts, |part| -> R<_> {
                let begin = (part as u128 * candidates as u128 / parts as u128) as usize;
                let end = ((part + 1) as u128 * candidates as u128 / parts as u128) as usize;
                let mut local = (lo, f64::NEG_INFINITY);
                for j in begin..end {
                    check_cancel(cancel)?;
                    let candidate = lo + j * step;
                    let s = score(candidate, step);
                    if s > local.1 {
                        local = (candidate, s);
                    }
                }
                Ok(local)
            });
            for range in ranges {
                let (candidate, s) = range?;
                if s > merit {
                    best = candidate;
                    merit = s;
                }
            }
            if step > 1 {
                merit = score(best, 1);
                for candidate in best.saturating_sub(step).max(lo)..=(best + step).min(hi) {
                    let s = score(candidate, 1);
                    if s > merit {
                        best = candidate;
                        merit = s;
                    }
                }
            }
            plan[i] = best;
        }
        Ok(plan)
    }

    // A low-pass kernel is necessary when playback speed raises the pitch.
    // Scale its support with decimation, and normalise at both file edges.
    fn resample(&self, out: &mut [f64], position: f64, opts: Stretch) {
        let width = opts.tempo.max(1.0);
        let radius = width * opts.sinc_lobes as f64;
        let first = (position - radius).ceil().max(0.0) as usize;
        let end = ((position + radius).ceil() as usize).min(self.frames());
        let mut sum = 0.0;
        for i in first..end {
            let x = PI * (i as f64 - position);
            let t = x / width;
            let sinc = if t.abs() < f64::EPSILON {
                1.0
            } else {
                t.sin() / t
            };
            let w = sinc * (0.5 + 0.5 * (x / radius).cos());
            sum += w;
            for (dest, value) in out.iter_mut().zip(self.at(i)) {
                *dest += w * value;
            }
        }
        for sample in out {
            *sample /= sum;
        }
    }
}

#[derive(Default, Clone, Copy)]
struct Energy {
    power: f64,
    flux: f64,
    peak: f64,
    index: usize,
}

struct FrameAnalysis {
    re: Vec<Vec<f64>>,
    im: Vec<Vec<f64>>,
    mag: Vec<f64>,
    omega: Vec<f64>,
}

/// Channel-linked STFT harmonic-percussive separation (HPSS) with exact
/// residual partition (`harmonic + percussive == input`). Chunk boundaries
/// depend only on signal length so results are bit-identical for any worker
/// count and peak scratch stays bounded on long recordings.
fn separate_hpss(
    input: &Signal<'_>,
    n_hpss: usize,
    harmonic_filter_ms: f64,
    percussive_filter_hz: f64,
    pool: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<Option<(Vec<f64>, Vec<f64>)>> {
    if harmonic_filter_ms <= 0.0
        || percussive_filter_hz <= 0.0
        || !harmonic_filter_ms.is_finite()
        || !percussive_filter_hz.is_finite()
    {
        return Ok(None);
    }
    let total_frames = input.frames();
    let hop = n_hpss / 4;
    let bins = n_hpss / 2 + 1;
    let num_frames = total_frames.div_ceil(hop) + 3;
    if total_frames < 64 || num_frames < 5 {
        return Ok(None);
    }
    let dt = hop as f64 / f64::from(input.rate);
    let df = f64::from(input.rate) / n_hpss as f64;
    let l_h = (((harmonic_filter_ms / 1000.0) / dt).round().max(3.0) as usize | 1)
        .min(num_frames | 1)
        .max(3);
    let r_h = l_h / 2;
    let l_p = ((percussive_filter_hz / df).round().max(3.0) as usize | 1)
        .min(bins | 1)
        .max(3);
    let r_p = l_p / 2;

    let plan = FftPlan::new(n_hpss)?;
    let channels = input.channels;
    let mut harmonic = buffer::<f64>(input.data.len())?;
    let chunk_frames = 128usize;
    let total_chunks = num_frames.div_ceil(chunk_frames);
    let wave_chunks = pool.workers.max(1);
    let ola_scale = 1.0 / 1.5;

    let mut chunk_base = 0;
    while chunk_base < total_chunks {
        check_cancel(cancel)?;
        let count = (total_chunks - chunk_base).min(wave_chunks);
        let outputs = pool.ordered(count, |offset| -> R<(usize, Vec<f64>)> {
            let chunk_idx = chunk_base + offset;
            let m_start = chunk_idx * chunk_frames;
            let m_end = (m_start + chunk_frames).min(num_frames);
            let halo_lo = m_start.saturating_sub(r_h);
            let halo_hi = (m_end + r_h).min(num_frames);
            let halo_len = halo_hi - halo_lo;

            let mut mag = buffer::<f64>(halo_len * bins)?;
            let mut re = buffer::<f64>(n_hpss)?;
            let mut im = buffer::<f64>(n_hpss)?;
            let mut power = buffer::<f64>(bins)?;

            for (local_m, m) in (halo_lo..halo_hi).enumerate() {
                check_cancel(cancel)?;
                let start = (m as isize - 3) * hop as isize;
                power.fill(0.0);
                for ch in 0..channels {
                    plan.extract_channel(input, start, ch, &mut re, &mut im);
                    plan.forward(&mut re, &mut im);
                    for k in 0..bins {
                        power[k] += re[k] * re[k] + im[k] * im[k];
                    }
                }
                let row = &mut mag[local_m * bins..(local_m + 1) * bins];
                for k in 0..bins {
                    row[k] = power[k].sqrt();
                }
            }

            let first_sample = ((m_start as isize - 3) * hop as isize).max(0) as usize;
            let last_sample = (((m_end - 1) as isize - 3) * hop as isize + n_hpss as isize)
                .clamp(0, total_frames as isize) as usize;
            let span_frames = last_sample.saturating_sub(first_sample);
            let mut local_out = buffer::<f64>(span_frames * channels)?;
            let mut mask_h = buffer::<f64>(bins)?;
            let mut scratch_h = buffer::<f64>(l_h)?;
            let mut scratch_p = buffer::<f64>(l_p)?;

            for m in m_start..m_end {
                check_cancel(cancel)?;
                let local_m = m - halo_lo;
                let row_m = &mag[local_m * bins..(local_m + 1) * bins];
                for k in 0..bins {
                    for (idx, dt_off) in (-(r_h as isize)..=(r_h as isize)).enumerate() {
                        let tm = m as isize + dt_off;
                        scratch_h[idx] = if tm >= 0 && (tm as usize) < num_frames {
                            mag[(tm as usize - halo_lo) * bins + k]
                        } else {
                            0.0
                        };
                    }
                    let h = median_in_place(&mut scratch_h);
                    for (idx, df_off) in (-(r_p as isize)..=(r_p as isize)).enumerate() {
                        let fk = (k as isize + df_off).clamp(0, (bins - 1) as isize) as usize;
                        scratch_p[idx] = row_m[fk];
                    }
                    let p = median_in_place(&mut scratch_p);
                    let h2 = h * h;
                    let p2 = p * p;
                    let h4 = h2 * h2;
                    let p4 = p2 * p2;
                    let denom = h4 + p4;
                    mask_h[k] = if denom > 0.0 { h4 / denom } else { 0.0 };
                }

                let start = (m as isize - 3) * hop as isize;
                for ch in 0..channels {
                    plan.extract_channel(input, start, ch, &mut re, &mut im);
                    plan.forward(&mut re, &mut im);
                    for k in 0..bins {
                        let g = mask_h[k];
                        re[k] *= g;
                        im[k] *= g;
                    }
                    im[0] = 0.0;
                    im[bins - 1] = 0.0;
                    for k in 1..bins - 1 {
                        re[n_hpss - k] = re[k];
                        im[n_hpss - k] = -im[k];
                    }
                    plan.inverse(&mut re, &mut im);
                    for j in 0..n_hpss {
                        let sample_idx = start + j as isize;
                        if sample_idx >= first_sample as isize
                            && (sample_idx as usize) < last_sample
                        {
                            let dst = (sample_idx as usize - first_sample) * channels + ch;
                            local_out[dst] += re[j] * plan.window[j] * ola_scale;
                        }
                    }
                }
            }
            Ok((first_sample, local_out))
        });

        for piece in outputs {
            let (first_sample, local_out) = piece?;
            let dst_start = first_sample * channels;
            for (dst, &src) in harmonic[dst_start..dst_start + local_out.len()]
                .iter_mut()
                .zip(&local_out)
            {
                *dst += src;
            }
        }
        chunk_base += count;
    }

    let mut percussive = buffer::<f64>(input.data.len())?;
    for ((p, &orig), &h) in percussive.iter_mut().zip(input.data).zip(&harmonic) {
        *p = orig - h;
    }
    Ok(Some((harmonic, percussive)))
}

/// Channel-coherent Identity Phase-Locked Phase Vocoder (Laroche & Dolson).
/// Every channel shares the same per-bin phase rotation so stereo/surround
/// imaging, polarity, and amplitude ratios remain exact.
fn stretch_harmonic_pv(
    input: &Signal<'_>,
    output_frames: usize,
    tempo: f64,
    n_pv: usize,
    pool: &ConversionSchedule,
    cancel: Option<&AtomicBool>,
) -> R<Vec<f64>> {
    let channels = input.channels;
    let mut out = buffer::<f64>(output_frames * channels)?;
    if input.peak_abs() == 0.0 {
        return Ok(out);
    }

    let plan = FftPlan::new(n_pv)?;
    let hs = n_pv / 4;
    let h_ref = (n_pv / 8).max(1);
    let bins = n_pv / 2 + 1;
    let num_syn = output_frames.div_ceil(hs) + 1;

    // Deterministic batch size bounded to ~8 MiB of complex spectra independent
    // of worker count so results are bit-identical across worker configurations.
    let bytes_per_frame = channels.saturating_mul(bins).saturating_mul(16).max(1);
    let batch_size = (8 * 1024 * 1024 / bytes_per_frame).clamp(1, 64);

    let mut win_norm = buffer::<f64>(output_frames)?;
    let mut psi = buffer::<f64>(bins)?;
    let mut next_psi = buffer::<f64>(bins)?;
    let mut prev_frame: Option<FrameAnalysis> = None;

    let mut batch_start = 0;
    while batch_start < num_syn {
        check_cancel(cancel)?;
        let batch_end = (batch_start + batch_size).min(num_syn);
        let batch_len = batch_end - batch_start;
        let parts = pool.workers.min(batch_len).max(1);

        // Pass 1: Parallel STFT analysis + small-hop instantaneous frequency.
        let analyzed_parts = pool.ordered(parts, |part| -> R<Vec<FrameAnalysis>> {
            let lo = part * batch_len / parts;
            let hi = (part + 1) * batch_len / parts;
            let mut frames = Vec::with_capacity(hi - lo);
            let mut re = buffer::<f64>(n_pv)?;
            let mut im = buffer::<f64>(n_pv)?;
            let mut ref_re = buffer::<f64>(n_pv)?;
            let mut ref_im = buffer::<f64>(n_pv)?;
            let mut cr = buffer::<f64>(bins)?;
            let mut ci = buffer::<f64>(bins)?;
            let mut power = buffer::<f64>(bins)?;

            for local in lo..hi {
                check_cancel(cancel)?;
                let u = batch_start + local;
                let ana_center = ((u * hs) as f64 * tempo).round() as isize;
                let ana_start = ana_center - (n_pv / 2) as isize;
                let forward_ref = ana_center < (n_pv / 2) as isize;
                let ref_start = if forward_ref {
                    ana_start + h_ref as isize
                } else {
                    ana_start - h_ref as isize
                };

                let mut ch_re = Vec::with_capacity(channels);
                let mut ch_im = Vec::with_capacity(channels);
                power.fill(0.0);
                cr.fill(0.0);
                ci.fill(0.0);

                for ch in 0..channels {
                    plan.extract_channel(input, ana_start, ch, &mut re, &mut im);
                    plan.forward(&mut re, &mut im);
                    plan.extract_channel(input, ref_start, ch, &mut ref_re, &mut ref_im);
                    plan.forward(&mut ref_re, &mut ref_im);

                    let mut r_half = buffer::<f64>(bins)?;
                    let mut i_half = buffer::<f64>(bins)?;
                    r_half.copy_from_slice(&re[..bins]);
                    i_half.copy_from_slice(&im[..bins]);
                    for k in 0..bins {
                        let (xr, xi) = (r_half[k], i_half[k]);
                        let (rr, ri) = (ref_re[k], ref_im[k]);
                        power[k] += xr * xr + xi * xi;
                        if forward_ref {
                            cr[k] += rr * xr + ri * xi;
                            ci[k] += ri * xr - rr * xi;
                        } else {
                            cr[k] += xr * rr + xi * ri;
                            ci[k] += xi * rr - xr * ri;
                        }
                    }
                    ch_re.push(r_half);
                    ch_im.push(i_half);
                }

                let mut mag = buffer::<f64>(bins)?;
                let mut omega = buffer::<f64>(bins)?;
                let bin_step = TAU / n_pv as f64;
                for k in 0..bins {
                    mag[k] = power[k].sqrt();
                    let expected = bin_step * k as f64 * h_ref as f64;
                    let dphi = ci[k].atan2(cr[k]);
                    let dev = wrap_pi(dphi - expected);
                    omega[k] = bin_step * k as f64 + dev / h_ref as f64;
                }
                frames.push(FrameAnalysis {
                    re: ch_re,
                    im: ch_im,
                    mag,
                    omega,
                });
            }
            Ok(frames)
        });

        let mut batch_frames = Vec::with_capacity(batch_len);
        for chunk in analyzed_parts {
            batch_frames.extend(chunk?);
        }

        // Pass 2: Fast sequential identity phase locking across frames in batch.
        let mut batch_psi = Vec::with_capacity(batch_len);
        let mut peaks = Vec::new();
        for local in 0..batch_len {
            check_cancel(cancel)?;
            let u = batch_start + local;
            if u == 0 {
                psi.fill(0.0);
                batch_psi.push(psi.clone());
                continue;
            }
            let curr = &batch_frames[local];
            let prev = if local == 0 {
                prev_frame.as_ref().expect("previous batch frame exists")
            } else {
                &batch_frames[local - 1]
            };

            let max_mag = curr.mag.iter().copied().fold(0.0_f64, f64::max);
            let floor = max_mag * 1e-9;
            peaks.clear();
            if floor > 0.0 {
                for p in 1..bins - 1 {
                    let mp = curr.mag[p];
                    if mp > floor && mp > curr.mag[p - 1] && mp >= curr.mag[p + 1] {
                        peaks.push(p);
                    }
                }
            }

            if peaks.is_empty() {
                next_psi.fill(0.0);
            } else {
                for idx in 0..peaks.len() {
                    let p = peaks[idx];
                    let lo = if idx == 0 {
                        0
                    } else {
                        let prev_p = peaks[idx - 1];
                        let mut min_k = prev_p;
                        let mut min_v = curr.mag[prev_p];
                        for k in prev_p + 1..=p {
                            if curr.mag[k] < min_v {
                                min_v = curr.mag[k];
                                min_k = k;
                            }
                        }
                        min_k
                    };
                    let hi = if idx + 1 == peaks.len() {
                        bins
                    } else {
                        let next_p = peaks[idx + 1];
                        let mut min_k = p;
                        let mut min_v = curr.mag[p];
                        for k in p + 1..=next_p {
                            if curr.mag[k] < min_v {
                                min_v = curr.mag[k];
                                min_k = k;
                            }
                        }
                        min_k
                    };

                    let mut cr = 0.0;
                    let mut ci = 0.0;
                    for ch in 0..channels {
                        let (xr, xi) = (curr.re[ch][p], curr.im[ch][p]);
                        let (pr, pi) = (prev.re[ch][p], prev.im[ch][p]);
                        cr += xr * pr + xi * pi;
                        ci += xi * pr - xr * pi;
                    }
                    let denom = curr.mag[p] * prev.mag[p];
                    let coh = if denom > 0.0 {
                        cr.hypot(ci) / denom
                    } else {
                        0.0
                    };
                    let peak_psi = if coh > 1e-4 {
                        wrap_pi(psi[p] + curr.omega[p] * hs as f64 - ci.atan2(cr))
                    } else {
                        0.0
                    };
                    for slot in &mut next_psi[lo..hi] {
                        *slot = peak_psi;
                    }
                }
                next_psi[0] = 0.0;
                next_psi[bins - 1] = 0.0;
            }
            psi.copy_from_slice(&next_psi);
            batch_psi.push(psi.clone());
        }

        // Pass 3: Parallel rotated synthesis IFFTs.
        let syn_parts = pool.ordered(parts, |part| -> R<Vec<(isize, Vec<f64>)>> {
            let lo = part * batch_len / parts;
            let hi = (part + 1) * batch_len / parts;
            let mut rendered = Vec::with_capacity(hi - lo);
            let mut re = buffer::<f64>(n_pv)?;
            let mut im = buffer::<f64>(n_pv)?;
            for local in lo..hi {
                check_cancel(cancel)?;
                let u = batch_start + local;
                let syn_start = (u * hs) as isize - (n_pv / 2) as isize;
                let frame = &batch_frames[local];
                let rot = &batch_psi[local];
                let mut grain = buffer::<f64>(n_pv * channels)?;
                for ch in 0..channels {
                    for k in 0..bins {
                        let (sin_p, cos_p) = rot[k].sin_cos();
                        let (xr, xi) = (frame.re[ch][k], frame.im[ch][k]);
                        re[k] = xr * cos_p - xi * sin_p;
                        im[k] = xr * sin_p + xi * cos_p;
                    }
                    im[0] = 0.0;
                    im[bins - 1] = 0.0;
                    for k in 1..bins - 1 {
                        re[n_pv - k] = re[k];
                        im[n_pv - k] = -im[k];
                    }
                    plan.inverse(&mut re, &mut im);
                    for j in 0..n_pv {
                        grain[j * channels + ch] = re[j] * plan.window[j];
                    }
                }
                rendered.push((syn_start, grain));
            }
            Ok(rendered)
        });

        for part in syn_parts {
            for (syn_start, grain) in part? {
                for j in 0..n_pv {
                    let dst_frame = syn_start + j as isize;
                    if dst_frame >= 0 && (dst_frame as usize) < output_frames {
                        let df = dst_frame as usize;
                        let w = plan.window[j];
                        win_norm[df] += w * w;
                        let base = df * channels;
                        let src = j * channels;
                        for ch in 0..channels {
                            out[base + ch] += grain[src + ch];
                        }
                    }
                }
            }
        }

        prev_frame = batch_frames.pop();
        batch_start = batch_end;
    }

    for (df, &norm) in win_norm.iter().enumerate() {
        if norm > 0.0 {
            let inv = 1.0 / norm;
            let base = df * channels;
            for ch in 0..channels {
                out[base + ch] *= inv;
            }
        }
    }
    Ok(out)
}

impl Stretch {
    // Find energy and high-frequency attacks using non-overlapping short
    // windows. Each measurement includes the difference across its left edge.
    fn attacks(
        &self,
        input: &Signal,
        length: usize,
        noise_floor: f64,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<Vec<usize>> {
        let block = (length / 3).max(1);
        let count = input.frames().div_ceil(block);
        let mut found = Vec::new();
        let mut prev = Energy::default();
        let width = pool.workers.min(count);
        let partition = count.div_ceil(width);
        let sections = pool.ordered(width, |part| -> R<Vec<Energy>> {
            let first = (part * partition).min(count);
            let end = (first + partition).min(count);
            let mut levels = buffer::<Energy>(end - first)?;
            for (offset, level) in levels.iter_mut().enumerate() {
                check_cancel(cancel)?;
                let start = (first + offset) * block;
                for i in start..(start + block).min(input.frames()) {
                    for (&x, &y) in input.at(i).iter().zip(input.at(i.saturating_sub(1))) {
                        let diff = (x - y).abs();
                        level.power += x * x;
                        level.flux += diff * diff;
                        if diff > level.peak || (i == 0 && x.abs() > level.peak) {
                            level.peak = diff.max(if i == 0 { x.abs() } else { 0.0 });
                            level.index = i;
                        }
                    }
                }
            }
            Ok(levels)
        });
        for section in sections {
            for e in section? {
                if e.peak > noise_floor
                    && (e.power > prev.power * self.transient_threshold
                        || e.flux > prev.flux * self.transient_threshold)
                    && found.last().is_none_or(|&last| e.index >= last + length)
                {
                    found.push(e.index);
                }
                prev.power = e.power.max((prev.power + e.power) * 0.5);
                prev.flux = e.flux.max((prev.flux + e.flux) * 0.5);
            }
        }
        Ok(found)
    }

    fn render_wsola(
        self,
        samples: &[f64],
        channels: usize,
        rate: u32,
        output: usize,
        noise_floor: f64,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<(Vec<f64>, usize)> {
        let mut input = Signal {
            data: samples,
            channels,
            rate,
        };
        let len = output
            .checked_mul(channels)
            .ok_or("Tempo output is too large")?;
        let mut result = buffer::<f64>(len)?;
        if input.peak_abs() == 0.0 {
            return Ok((result, 0));
        }
        let length = input.samples(self.transient_ms).max(1);
        let mut bed;
        let attacks = if self.preserve_transients {
            let events = self.attacks(&input, length, noise_floor, pool, cancel)?;
            // Remove the short attacks from the stretchable bed. Replace
            // each by a continuation from before it, fading back into the
            // source. The attack is put back exactly once on the new clock.
            bed = buffer::<f64>(samples.len())?;
            bed.copy_from_slice(samples);
            for &event in &events {
                let start = event.saturating_sub(length / 3);
                for i in start..(event + length).min(input.frames()) {
                    let mix = envelope(i, event, length);
                    for ch in 0..channels {
                        let before = if start >= length * 2 {
                            bed[(i - length * 2) * channels + ch]
                        } else {
                            0.0
                        };
                        let p = i * channels + ch;
                        bed[p] += mix * (before - bed[p]);
                    }
                }
            }
            input.data = &bed;
            events
        } else {
            Vec::new()
        };
        let hop = (input.samples(self.window_ms) / 2)
            .min(input.frames() / 4)
            .max(1);
        let plan = if input.frames() >= 2 * hop {
            input.placements(self, hop, output, pool, cancel)?
        } else {
            Vec::new()
        };
        let parts = pool.workers.min(output).max(1);
        let stripes = pool.ordered(parts, |part| -> R<Vec<f64>> {
            let start = (part as u128 * output as u128 / parts as u128) as usize;
            let end = ((part + 1) as u128 * output as u128 / parts as u128) as usize;
            let mut stripe = buffer::<f64>((end - start) * channels)?;
            for (offset, dest) in stripe.chunks_exact_mut(channels).enumerate() {
                check_cancel(cancel)?;
                let frame = start + offset;
                if plan.is_empty() {
                    let src = ((frame as f64 * self.tempo).round() as usize)
                        .min(input.frames() - 1);
                    dest.copy_from_slice(input.at(src));
                } else {
                    let grain = frame / hop;
                    let within = frame % hop;
                    let b = input.at(plan[grain] + within);
                    if grain == 0 {
                        dest.copy_from_slice(b);
                    } else {
                        let a = input.at(plan[grain - 1] + hop + within);
                        let mix = 0.5 - 0.5 * (PI * within as f64 / hop as f64).cos();
                        for c in 0..channels {
                            dest[c] = a[c] + mix * (b[c] - a[c]);
                        }
                    }
                }
            }
            Ok(stripe)
        });
        let mut cursor = 0;
        for stripe in stripes {
            let stripe = stripe?;
            result[cursor..cursor + stripe.len()].copy_from_slice(&stripe);
            cursor += stripe.len();
        }
        for &event in &attacks {
            check_cancel(cancel)?;
            let target = ((event as f64 / self.tempo).round() as usize).min(output - 1);
            let first = event.saturating_sub((length / 3).min(target));
            let end = (event + length.min(output - target)).min(input.frames());
            for i in first..end {
                let mix = envelope(i, event, length);
                let dst = (target + i - event) * channels;
                for ch in 0..channels {
                    result[dst + ch] += mix * (samples[i * channels + ch] - result[dst + ch]);
                }
            }
        }
        Ok((result, attacks.len()))
    }

    pub(super) fn render(
        self,
        samples: &[f64],
        channels: usize,
        rate: u32,
        pool: &ConversionSchedule,
        cancel: Option<&AtomicBool>,
    ) -> R<(Vec<f64>, usize)> {
        check_cancel(cancel)?;
        if channels == 0
            || rate == 0
            || samples.is_empty()
            || samples.len() % channels != 0
            || samples.iter().any(|v| !v.is_finite())
        {
            return Err("Invalid audio sample frames".into());
        }
        let input = Signal {
            data: samples,
            channels,
            rate,
        };
        let output = frames(input.frames(), self.tempo)?;
        let len = output
            .checked_mul(channels)
            .ok_or("Tempo output is too large")?;
        let copy = self.tempo == 1.0 || input.frames() == 1;
        if copy {
            let parts = pool.workers.min(output).max(1);
            let stripes = pool.ordered(parts, |part| -> R<Vec<f64>> {
                let start = (part as u128 * output as u128 / parts as u128) as usize;
                let end = ((part + 1) as u128 * output as u128 / parts as u128) as usize;
                let mut stripe = buffer::<f64>((end - start) * channels)?;
                for (offset, dest) in stripe.chunks_exact_mut(channels).enumerate() {
                    check_cancel(cancel)?;
                    let frame = start + offset;
                    dest.copy_from_slice(input.at(frame.min(input.frames() - 1)));
                }
                Ok(stripe)
            });
            let mut result = buffer::<f64>(len)?;
            let mut cursor = 0;
            for stripe in stripes {
                let stripe = stripe?;
                result[cursor..cursor + stripe.len()].copy_from_slice(&stripe);
                cursor += stripe.len();
            }
            return Ok((result, 0));
        }

        if !self.preserve_pitch {
            let mut resampled_input = Signal {
                data: samples,
                channels,
                rate,
            };
            let length = input.samples(self.transient_ms).max(1);
            let mut bed;
            let attacks = if self.preserve_transients {
                let events = self.attacks(&input, length, 0.0, pool, cancel)?;
                bed = buffer::<f64>(samples.len())?;
                bed.copy_from_slice(samples);
                for &event in &events {
                    let start = event.saturating_sub(length / 3);
                    for i in start..(event + length).min(input.frames()) {
                        let mix = envelope(i, event, length);
                        for ch in 0..channels {
                            let before = if start >= length * 2 {
                                bed[(i - length * 2) * channels + ch]
                            } else {
                                0.0
                            };
                            let p = i * channels + ch;
                            bed[p] += mix * (before - bed[p]);
                        }
                    }
                }
                resampled_input.data = &bed;
                events
            } else {
                Vec::new()
            };
            let parts = pool.workers.min(output).max(1);
            let stripes = pool.ordered(parts, |part| -> R<Vec<f64>> {
                let start = (part as u128 * output as u128 / parts as u128) as usize;
                let end = ((part + 1) as u128 * output as u128 / parts as u128) as usize;
                let mut stripe = buffer::<f64>((end - start) * channels)?;
                for (offset, dest) in stripe.chunks_exact_mut(channels).enumerate() {
                    check_cancel(cancel)?;
                    let frame = start + offset;
                    resampled_input.resample(dest, frame as f64 * self.tempo, self);
                }
                Ok(stripe)
            });
            let mut result = buffer::<f64>(len)?;
            let mut cursor = 0;
            for stripe in stripes {
                let stripe = stripe?;
                result[cursor..cursor + stripe.len()].copy_from_slice(&stripe);
                cursor += stripe.len();
            }
            for &event in &attacks {
                check_cancel(cancel)?;
                let target = ((event as f64 / self.tempo).round() as usize).min(output - 1);
                let first = event.saturating_sub((length / 3).min(target));
                let end = (event + length.min(output - target)).min(input.frames());
                for i in first..end {
                    let mix = envelope(i, event, length);
                    let dst = (target + i - event) * channels;
                    for ch in 0..channels {
                        result[dst + ch] += mix * (samples[i * channels + ch] - result[dst + ch]);
                    }
                }
            }
            if result.iter().any(|x| !x.is_finite()) {
                return Err("Tempo processing produced a non-finite sample".into());
            }
            return Ok((result, attacks.len()));
        }

        let global_peak = input.peak_abs();
        if global_peak == 0.0 {
            return Ok((buffer::<f64>(len)?, 0));
        }

        let target_hpss = (self.window_ms * f64::from(rate) / 1000.0).round() as usize;
        let max_pow2 = input.frames().next_power_of_two().max(64);
        let n_hpss = nearest_pow2(target_hpss, 64, max_pow2);

        let (result, attack_count) = if let Some((harmonic, percussive)) = separate_hpss(
            &input,
            n_hpss,
            self.harmonic_filter_ms,
            self.percussive_filter_hz,
            pool,
            cancel,
        )? {
            let n_pv = (n_hpss * 2).min(max_pow2.max(n_hpss));
            let harmonic_sig = Signal {
                data: &harmonic,
                channels,
                rate,
            };
            let mut y_h = stretch_harmonic_pv(&harmonic_sig, output, self.tempo, n_pv, pool, cancel)?;
            let noise_floor = global_peak * 1e-4;
            let (y_p, attacks) =
                self.render_wsola(&percussive, channels, rate, output, noise_floor, pool, cancel)?;
            for (h, &p) in y_h.iter_mut().zip(&y_p) {
                *h += p;
            }
            (y_h, attacks)
        } else {
            self.render_wsola(samples, channels, rate, output, 0.0, pool, cancel)?
        };

        if result.iter().any(|x| !x.is_finite()) {
            return Err("Tempo processing produced a non-finite sample".into());
        }
        Ok((result, attack_count))
    }
}

// Flat at the attack, with raised-cosine edges before and after.
fn envelope(i: usize, event: usize, length: usize) -> f64 {
    let phase = if i < event {
        (event - i) as f64 / (length / 3).max(1) as f64
    } else {
        (2.0 * (i - event) as f64 / length as f64 - 1.0).max(0.0)
    };
    0.5 + 0.5 * (PI * phase).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn options(tempo: f64) -> Stretch {
        Stretch {
            tempo,
            preserve_pitch: true,
            preserve_transients: true,
            window_ms: 40.0,
            search_ms: 15.0,
            transient_ms: 6.0,
            transient_threshold: 4.0,
            harmonic_filter_ms: 200.0,
            percussive_filter_hz: 1000.0,
            sinc_lobes: 16,
        }
    }

    fn tone(rate: u32, frequency: f64) -> Vec<f64> {
        (0..rate)
            .map(|i| (TAU * frequency * f64::from(i) / f64::from(rate)).sin() * 0.5)
            .collect()
    }

    fn amplitude(samples: &[f64], rate: u32, frequency: f64) -> f64 {
        let mut a = 0.0;
        let mut b = 0.0;
        for (index, sample) in samples.iter().enumerate() {
            let phase = TAU * frequency * index as f64 / f64::from(rate);
            a += sample * phase.cos();
            b += sample * phase.sin();
        }
        2.0 * a.hypot(b) / samples.len() as f64
    }

    /// Measure slow envelope modulation (warble) of a stationary polyphonic signal
    /// by computing RMS over 100 ms blocks in the interior (long enough to average
    /// out natural chord cross-terms) and returning the coefficient of variation.
    fn envelope_modulation(samples: &[f64], rate: u32) -> f64 {
        let margin = (rate as usize) / 8;
        let interior = &samples[margin..samples.len() - margin];
        let block = ((rate as usize) / 10).max(1);
        let rms: Vec<f64> = interior
            .chunks_exact(block)
            .map(|c| (c.iter().map(|x| x * x).sum::<f64>() / c.len() as f64).sqrt())
            .collect();
        let mean = rms.iter().sum::<f64>() / rms.len() as f64;
        let var = rms.iter().map(|&r| (r - mean) * (r - mean)).sum::<f64>() / rms.len() as f64;
        var.sqrt() / mean
    }

    #[test]
    fn pitch_and_duration_are_independent_in_both_directions() {
        let pool = ConversionSchedule::new(3, 1024);
        let rate = 24000;
        let input = tone(rate, 440.0);
        for tempo in [0.625, 1.37, 2.0] {
            let mut config = options(tempo);
            let (out, _) = config.render(&input, 1, rate, &pool, None).unwrap();
            assert_eq!(out.len(), (input.len() as f64 / tempo).round() as usize);
            let pitch = amplitude(&out, rate, 440.0);
            assert!(pitch > 0.35, "tempo {tempo} original amplitude {pitch}");
            assert!(amplitude(&out, rate, 440.0 * tempo) < 0.05);
            config.preserve_pitch = false;
            let (out, _) = config.render(&input, 1, rate, &pool, None).unwrap();
            assert!(amplitude(&out, rate, 440.0 * tempo) > 0.4);
        }
        assert_eq!(pool.observed_workers(), 3);
    }

    #[test]
    fn one_attack_at_the_scaled_time_even_when_a_grain_would_skip_it() {
        let pool = ConversionSchedule::new(2, 1024);
        let mut input = vec![0.0; 44100];
        for i in [0, 7443, 33667, 44099] {
            input[i] = 0.95;
        }
        for tempo in [0.4, 1.93, 4.0] {
            let mut opts = options(tempo);
            let (out, count) = opts.render(&input, 1, 44100, &pool, None).unwrap();
            assert_eq!(count, 4);
            let peaks: Vec<_> = out
                .iter()
                .enumerate()
                .filter(|(_, v)| v.abs() > 0.01)
                .map(|(i, _)| i)
                .collect();
            let expected = [0, 7443, 33667, 44099]
                .map(|i| ((i as f64 / tempo).round() as usize).min(out.len() - 1));
            assert_eq!(peaks, expected);
            opts.preserve_transients = false;
            let (plain, count) = opts.render(&input, 1, 44100, &pool, None).unwrap();
            assert_eq!(count, 0);
            assert_ne!(out, plain);
        }
    }

    #[test]
    fn linked_channels_keep_phase_and_worker_count_cannot_change_samples() {
        let mono = tone(16000, 317.0);
        let samples: Vec<_> = mono
            .into_iter()
            .flat_map(|x| [x, -x, 0.0, x / 2.0, -x / 2.0, 0.0])
            .collect();
        let render = |workers| {
            options(0.81)
                .render(
                    &samples,
                    6,
                    16000,
                    &ConversionSchedule::new(workers, 1024),
                    None,
                )
                .unwrap()
                .0
        };
        let out = render(1);
        assert_eq!(out, render(5));
        for f in out.chunks_exact(6) {
            assert_eq!(f, [f[0], -f[0], 0.0, f[0] / 2.0, -f[0] / 2.0, 0.0]);
        }
    }

    #[test]
    fn polyphonic_chord_preserves_all_voices_without_wsola_warble() {
        let pool = ConversionSchedule::new(2, 1024);
        let rate = 24000u32;
        let len = (rate as usize) * 3 / 2;
        // Four-voice major-seventh chord with non-coincident periods.
        let freqs = [261.63, 329.63, 392.00, 493.88];
        let input: Vec<f64> = (0..len)
            .map(|i| {
                let t = i as f64 / f64::from(rate);
                freqs.iter().map(|&f| (TAU * f * t).sin() * 0.18).sum()
            })
            .collect();

        let mod_input = envelope_modulation(&input, rate);
        for tempo in [0.73, 1.37] {
            let hybrid = options(tempo);
            let (out, _) = hybrid.render(&input, 1, rate, &pool, None).unwrap();
            assert_eq!(out.len(), (len as f64 / tempo).round() as usize);
            let margin = out.len() / 8;
            let mid = &out[margin..out.len() - margin];
            let mut chord_power = 0.0;
            for &f in &freqs {
                let amp = amplitude(mid, rate, f);
                assert!(
                    amp > 0.16,
                    "tempo {tempo} voice {f} Hz lost amplitude ({amp:.4})"
                );
                chord_power += 0.5 * amp * amp;
            }
            let total_power = mid.iter().map(|x| x * x).sum::<f64>() / mid.len() as f64;
            let purity_hybrid = chord_power / total_power;
            assert!(
                purity_hybrid > 0.95,
                "tempo {tempo} hybrid spectral purity too low: {purity_hybrid:.4}"
            );

            // Compare spectral purity and envelope stability against pure WSOLA (HPSS disabled).
            let mut wsola_only = options(tempo);
            wsola_only.harmonic_filter_ms = 0.0;
            let (wsola_out, _) = wsola_only.render(&input, 1, rate, &pool, None).unwrap();
            let wsola_mid = &wsola_out[margin..wsola_out.len() - margin];
            let wsola_chord_power: f64 = freqs
                .iter()
                .map(|&f| {
                    let a = amplitude(wsola_mid, rate, f);
                    0.5 * a * a
                })
                .sum();
            let wsola_total_power =
                wsola_mid.iter().map(|x| x * x).sum::<f64>() / wsola_mid.len() as f64;
            let purity_wsola = wsola_chord_power / wsola_total_power;
            assert!(
                purity_hybrid > purity_wsola + 0.05,
                "tempo {tempo} expected hybrid spectral purity ({purity_hybrid:.4}) well above pure WSOLA ({purity_wsola:.4})"
            );
            let mod_hybrid = envelope_modulation(&out, rate);
            let mod_wsola = envelope_modulation(&wsola_out, rate);
            assert!(
                mod_hybrid < mod_input + 0.025,
                "tempo {tempo} hybrid envelope modulation too high: {mod_hybrid:.4} vs input {mod_input:.4}"
            );
            assert!(
                mod_hybrid < mod_wsola,
                "tempo {tempo} expected hybrid modulation ({mod_hybrid:.4}) below pure WSOLA ({mod_wsola:.4})"
            );
        }
    }

    #[test]
    fn polyphonic_chord_with_percussive_attacks_preserves_both_layers() {
        let pool = ConversionSchedule::new(2, 1024);
        let rate = 44100u32;
        let len = (rate as usize) * 3 / 2; // 1.5 s
        let freqs = [261.63, 329.63, 392.00, 523.25];
        let hit_positions = [11025usize, 22050, 33075, 44100, 55125];
        let mut input = vec![0.0; len];
        for (i, sample) in input.iter_mut().enumerate() {
            let t = i as f64 / f64::from(rate);
            *sample = freqs.iter().map(|&f| (TAU * f * t).sin() * 0.12).sum();
        }
        // Layer crisp broadband percussive clicks (sharp 1 ms burst + rapid decay).
        for &hit in &hit_positions {
            for k in 0..220 {
                if hit + k < len {
                    let decay = (-(k as f64) / 30.0).exp();
                    // Deterministic high-frequency broadband burst.
                    let burst = ((k as f64 * 1.61803398875 * PI).sin()
                        + (k as f64 * 2.71828182846 * PI).cos())
                        * 0.35
                        * decay;
                    input[hit + k] += burst;
                }
            }
        }

        for tempo in [0.75, 1.35] {
            let (out, attacks) = options(tempo)
                .render(&input, 1, rate, &pool, None)
                .unwrap();
            assert_eq!(out.len(), (len as f64 / tempo).round() as usize);
            assert!(
                attacks >= hit_positions.len(),
                "tempo {tempo} expected at least {} protected attacks, got {attacks}",
                hit_positions.len()
            );

            // 1. All polyphonic chord voices stay intact at their original pitches.
            let margin = out.len() / 10;
            let mid = &out[margin..out.len() - margin];
            for &f in &freqs {
                let amp = amplitude(mid, rate, f);
                assert!(
                    amp > 0.095,
                    "tempo {tempo} chord voice {f} Hz weakened ({amp:.4})"
                );
            }

            // 2. Every percussive hit lands sharply at its scaled time with no pre-echo.
            let check_win = 180usize; // ~4 ms around target
            for &hit in &hit_positions {
                let target = ((hit as f64 / tempo).round() as usize).min(out.len() - 1);
                let hit_lo = target.saturating_sub(44);
                let hit_hi = (target + check_win).min(out.len());
                // High-pass first difference isolates the broadband percussive transient
                // from the lower-frequency chord.
                let transient_energy = |lo: usize, hi: usize| -> f64 {
                    if hi <= lo + 1 {
                        return 0.0;
                    }
                    let sum: f64 = out[lo..hi]
                        .windows(2)
                        .map(|w| {
                            let d = w[1] - w[0];
                            d * d
                        })
                        .sum();
                    (sum / (hi - lo - 1) as f64).sqrt()
                };
                let pre_lo = target.saturating_sub(900);
                let pre_hi = target.saturating_sub(250);
                let on_hit = transient_energy(hit_lo, hit_hi);
                let before_hit = transient_energy(pre_lo, pre_hi);
                assert!(
                    on_hit > before_hit * 3.0,
                    "tempo {tempo} hit at {hit} -> {target} lacked crisp attack contrast: on={on_hit:.4} pre={before_hit:.4}"
                );
            }
        }
    }

    #[test]
    fn pitch_following_downsampling_rejects_aliases() {
        let mut config = options(2.0);
        config.preserve_pitch = false;
        config.preserve_transients = false;
        let (result, _) = config
            .render(
                &tone(24000, 9600.0),
                1,
                24000,
                &ConversionSchedule::new(2, 1024),
                None,
            )
            .unwrap();
        assert!(amplitude(&result, 24000, 4800.0) < 0.001);
    }

    #[test]
    fn identity_short_silence_invalid_and_cancelled_inputs() {
        let pool = ConversionSchedule::new(2, 1024);
        let samples = [0.12345678901111, -1.2, 1.2];
        assert_eq!(
            options(1.0)
                .render(&samples, 1, 8000, &pool, None)
                .unwrap()
                .0,
            samples
        );
        for n in 1..100 {
            let out = options(0.5)
                .render(&vec![0.0; n], 1, 8000, &pool, None)
                .unwrap()
                .0;
            assert_eq!(out, vec![0.0; n * 2]);
        }
        for tempo in [0.0, -1.0, f64::INFINITY, f64::NAN, f64::MIN_POSITIVE] {
            assert!(frames(42, tempo).is_err());
        }
        assert!(options(1.0).render(&samples, 2, 8000, &pool, None).is_err());
        assert!(options(1.0)
            .render(&[f64::NAN], 1, 8000, &pool, None)
            .is_err());
        assert!(options(0.5)
            .render(&samples, 1, 8000, &pool, Some(&AtomicBool::new(true)))
            .is_err());
    }
}
