//! The live voice-isolate filter.
//!
//! A stem separation reads a whole file, so it cannot run on a stream that
//! has not finished arriving. This filter runs on one. It holds the frames
//! the harmonic median still reads, the overlap-add carry the synthesis
//! needs, and the samples that have arrived but not yet been framed, and it
//! turns each block of a live input into the voice that block carries.
//!
//! The lookahead is the width of the harmonic median: a frame cannot be
//! emitted until the frames on both sides of it have arrived, because the
//! median that keeps the sustaining pitches and drops the interrupts them is
//! centred on the frame it describes. Everything else - the percussive
//! median, the flatness, the centring, the band - reads one frame at a time,
//! so the filter adds no latency beyond that one median.
//!
//! The mask this filter applies is the voice mask of the stem separation,
//! computed by the same code over the same measurements, so a filter run and
//! a whole-file run agree on every sample both of them cover.

use super::stems::{
    band_weight, local_flatness, sharpen, stem_gain_for_policy, voice_evidence, SeparationPolicy,
    Stem,
};
use super::stft::{
    ceil_div, fft_worker_scratch_bytes, inverse_transform_in_place, padded_stft_frames,
    sliding_median, transform_in_place,
};

/// The magnitude floor the filter divides by.
const MAGNITUDE_FLOOR: f64 = 1e-30;

/// One analysed frame of one channel: the positive half of its spectrum.
struct FrameSpectrum {
    re: Vec<f64>,
    im: Vec<f64>,
}

/// A block-streaming voice isolate.
///
/// Feed blocks with [`VoiceIsolateFilter::push`] and end the stream with
/// [`VoiceIsolateFilter::flush`]; each call returns the samples the filter
/// has completed. The returned samples are always a whole number of frames
/// per channel, interleaved exactly as they arrived.
pub struct VoiceIsolateFilter {
    policy: SeparationPolicy,
    channels: usize,
    sample_rate: u32,
    pad: usize,
    window: Vec<f64>,
    /// The samples that arrived and have not yet been consumed by a frame,
    /// seeded with `pad` leading zero frames so sample zero sits under a full
    /// set of overlapping analysis windows.
    pending: Vec<f32>,
    /// The absolute interleaved index of `pending[0]` in the padded stream.
    pending_base: usize,
    /// Total real per-channel frames pushed into the filter so far.
    total_input_frames: usize,
    /// Total padded per-channel frames already produced by `emit_frame`.
    emitted_padded_frames: usize,
    /// The analysed frames held, one vector per channel, oldest first.
    spectra: Vec<Vec<FrameSpectrum>>,
    /// The global frame index of `spectra[channel][0]`.
    spectra_base: usize,
    /// The global index of the next frame to analyse.
    next_frame: usize,
    /// The global index of the next frame to emit.
    next_emit: usize,
    /// The overlap-add carry of every channel.
    carry: Vec<Vec<f64>>,
    /// The window energy behind every carry entry.
    energy: Vec<Vec<f64>>,
    /// Whether the stream has ended.
    ended: bool,
}

impl VoiceIsolateFilter {
    /// Build a filter for one channel count at one sample rate.
    pub fn new(
        policy: &SeparationPolicy,
        channels: usize,
        sample_rate: u32,
    ) -> Result<VoiceIsolateFilter, String> {
        if channels == 0 {
            return Err("audio_stem_separation: the filter needs at least one channel".to_owned());
        }
        let n = policy.fft_size;
        let pad = n.saturating_sub(policy.hop_size.max(1));
        Ok(VoiceIsolateFilter {
            policy: policy.clone(),
            channels,
            sample_rate,
            pad,
            window: super::stft::window_samples(policy.window, policy.kaiser_beta, n),
            pending: vec![0.0f32; pad.saturating_mul(channels)],
            pending_base: 0,
            total_input_frames: 0,
            emitted_padded_frames: 0,
            spectra: (0..channels).map(|_| Vec::new()).collect(),
            spectra_base: 0,
            next_frame: 0,
            next_emit: 0,
            carry: (0..channels).map(|_| vec![0.0f64; n]).collect(),
            energy: (0..channels).map(|_| vec![0.0f64; n]).collect(),
            ended: false,
        })
    }

    /// The number of samples the filter waits for before it can complete the
    /// first real output frame: the padded alignment plus the frames the
    /// harmonic median reads ahead.
    pub fn latency_samples(&self) -> usize {
        let hop = self.policy.hop_size.max(1);
        let pad = self.policy.fft_size.saturating_sub(hop);
        let first_real_frame = pad / hop;
        let half = self.policy.hpss_time_width / 2;
        first_real_frame
            .saturating_add(half)
            .saturating_mul(hop)
            .saturating_add(self.policy.fft_size)
            .saturating_sub(pad)
    }

    /// Estimate the peak resident bytes the live filter holds while streaming
    /// blocks of up to `block_samples` interleaved samples via
    /// [`VoiceIsolateFilter::push_into`] and [`VoiceIsolateFilter::flush_into`]
    /// over a stream of up to `total_stft_frames` STFT frames.
    ///
    /// Accounts for every live allocation driven by configurable parameters:
    /// held channel spectra, `pending` input carry plus the incoming block,
    /// overlap-add `carry`/`energy`/`window`, `analyse_frame` and `emit_frame`
    /// scratch (including `mid`, harmonic and percussive `sliding_median`
    /// buffers, `local_flatness` prefix buffers, and radix-2 or Bluestein FFT
    /// scratch for non-power-of-two `fft_size`).
    pub fn estimated_peak_bytes_streaming(
        policy: &SeparationPolicy,
        channels: usize,
        total_stft_frames: usize,
        block_samples: usize,
    ) -> u64 {
        let channels_u64 = channels.max(1) as u64;
        let fft = policy.fft_size as u64;
        let hop = policy.hop_size.max(1) as u64;
        let bins = (policy.fft_size / 2 + 1) as u64;
        let half = (policy.hpss_time_width / 2) as u64;
        let halo = ceil_div(policy.fft_size, policy.hop_size).max(1) as u64;
        let max_frames = total_stft_frames.max(1) as u64;
        let block_frames = (block_samples / channels.max(1)).max(1) as u64;
        // `run_into` interleaves analyse and emit frame-by-frame so held
        // spectra never exceed `keep + half + 1` frames, bounded by total frames.
        let keep = half.max(halo.saturating_sub(1));
        let held_frames = keep.saturating_add(half).saturating_add(1).min(max_frames);
        let span_frames = (policy.hpss_time_width as u64).min(max_frames).max(1);
        // Each held frame stores f64 real + imaginary planes plus two Vec headers.
        let spectra_bytes = channels_u64
            .saturating_mul(held_frames)
            .saturating_mul(bins.saturating_mul(16).saturating_add(48));
        // `pending` holds up to `fft_size` unframed carry samples (including
        // leading padding) per channel plus the full incoming block pushed in.
        let pending_bytes = fft
            .saturating_add(block_frames)
            .saturating_mul(channels_u64)
            .saturating_mul(4);
        // Persistent overlap-add `carry` + `energy` per channel plus `window`.
        let persistent_buffers = channels_u64
            .saturating_mul(fft)
            .saturating_mul(16)
            .saturating_add(fft.saturating_mul(8));
        let fft_scratch = fft_worker_scratch_bytes(policy.fft_size);
        // `analyse_frame` allocates `analysed` (one FrameSpectrum per channel)
        // plus one forward transform buffer set.
        let analyse_scratch = channels_u64
            .saturating_mul(bins.saturating_mul(16).saturating_add(48))
            .saturating_add(fft_scratch);
        // `emit_frame` builds `mid[span][bins]`, `harmonic`, `column` + time
        // sliding median, `percussive` freq sliding median, `local_flatness`
        // (out + 4 prefix/power vectors), `gains`, one emitted frame `out`,
        // and one inverse transform buffer set.
        let mid_bytes = span_frames.saturating_mul(bins.saturating_mul(8).saturating_add(24));
        let time_median_bytes = bins
            .saturating_mul(8)
            .saturating_add(
                span_frames
                    .saturating_mul(2)
                    .saturating_add((policy.hpss_time_width as u64).min(span_frames))
                    .saturating_add(1)
                    .saturating_mul(8),
            );
        let freq_median_bytes = bins
            .saturating_add((policy.hpss_freq_width as u64).min(bins))
            .saturating_add(1)
            .saturating_mul(8);
        let flatness_bytes = bins.saturating_mul(5).saturating_add(2).saturating_mul(8);
        let gains_and_out = bins
            .saturating_mul(8)
            .saturating_add(hop.saturating_mul(channels_u64).saturating_mul(4));
        let emit_scratch = mid_bytes
            .saturating_add(time_median_bytes)
            .saturating_add(freq_median_bytes)
            .saturating_add(flatness_bytes)
            .saturating_add(gains_and_out)
            .saturating_add(fft_scratch);
        spectra_bytes
            .saturating_add(pending_bytes)
            .saturating_add(persistent_buffers)
            .saturating_add(analyse_scratch.max(emit_scratch))
    }

    /// Estimate the peak resident bytes the live filter holds while processing
    /// a stream of up to `total_stft_frames` STFT frames via the collecting
    /// [`VoiceIsolateFilter::push`] / [`VoiceIsolateFilter::flush`] API.
    pub fn estimated_peak_bytes(
        policy: &SeparationPolicy,
        channels: usize,
        total_stft_frames: usize,
        block_samples: usize,
    ) -> u64 {
        let channels_u64 = channels.max(1) as u64;
        let hop = policy.hop_size.max(1) as u64;
        let half = (policy.hpss_time_width / 2) as u64;
        let max_frames = total_stft_frames.max(1) as u64;
        let block_frames = (block_samples / channels.max(1)).max(1);
        let block_stft_frames = ceil_div(block_frames, policy.hop_size).max(1) as u64;
        let emitted_frames = block_stft_frames
            .saturating_add(1)
            .max(half.saturating_add(1))
            .min(max_frames);
        let run_out_bytes = emitted_frames
            .saturating_mul(hop)
            .saturating_mul(channels_u64)
            .saturating_mul(4);
        Self::estimated_peak_bytes_streaming(policy, channels, total_stft_frames, block_samples)
            .saturating_add(run_out_bytes)
    }

    /// The latency in seconds at the sample rate the filter runs at.
    pub fn latency_seconds(&self) -> f64 {
        self.latency_samples() as f64 / self.sample_rate.max(1) as f64
    }

    /// Feed one block of the stream and forward each completed frame to `sink`
    /// as soon as its harmonic median window closes, without accumulating an
    /// unbounded per-call output vector.
    pub fn push_into<F>(&mut self, block: &[f32], sink: &mut F) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        if self.ended {
            return Err(
                "audio_stem_separation: the voice isolate filter has already been flushed"
                    .to_owned(),
            );
        }
        if block.len() % self.channels != 0 {
            return Err(format!(
                "audio_stem_separation: {} samples are not a whole number of {}-channel frames",
                block.len(),
                self.channels
            ));
        }
        self.total_input_frames = self
            .total_input_frames
            .saturating_add(block.len() / self.channels);
        self.pending.extend_from_slice(block);
        self.run_into(false, sink)
    }

    /// End the stream: analyse the frames the tail still forms and forward
    /// every remaining frame to `sink`.
    pub fn flush_into<F>(&mut self, sink: &mut F) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        if self.ended {
            return Ok(());
        }
        self.ended = true;
        self.run_into(true, sink)
    }

    /// Feed one block of the stream and return the samples it completed.
    pub fn push(&mut self, block: &[f32]) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        self.push_into(block, &mut |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    }

    /// End the stream: analyse the frames the tail still forms and emit
    /// everything the filter is holding.
    pub fn flush(&mut self) -> Result<Vec<f32>, String> {
        let mut out = Vec::new();
        self.flush_into(&mut |chunk| {
            out.extend_from_slice(chunk);
            Ok(())
        })?;
        Ok(out)
    }

    /// Analyse the frames that are now complete and forward each frame whose
    /// median window has closed directly to `sink`.
    ///
    /// Interleaving analysis and emission one frame at a time keeps held
    /// spectra bounded to the active median/overlap window regardless of how
    /// large `block` is, while producing bit-identical samples.
    fn run_into<F>(&mut self, ended: bool, sink: &mut F) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        let n = self.policy.fft_size;
        let hop = self.policy.hop_size;
        let half = self.policy.hpss_time_width / 2;

        // `pending` and `pending_base` count interleaved samples; frames are
        // counted in per-channel samples, so the arrival is divided by the
        // channel count before the frame target is computed from it.
        let channels = self.channels.max(1);
        let available = self.pending_base + self.pending.len();
        let available_samples = available / channels;
        let target = if ended {
            if self.total_input_frames == 0 {
                self.next_frame
            } else {
                padded_stft_frames(self.total_input_frames, n, hop).max(self.next_frame)
            }
        } else if available_samples >= n {
            ((available_samples - n) / hop + 1).max(self.next_frame)
        } else {
            self.next_frame
        };
        while self.next_frame < target {
            self.analyse_frame(self.next_frame);
            self.next_frame += 1;
            while self.next_emit < self.next_frame
                && self.next_emit.saturating_add(half) < self.next_frame
            {
                let emitted = self.emit_frame(self.next_emit)?;
                self.forward_emitted(&emitted, sink)?;
                self.next_emit += 1;
            }
        }
        if ended {
            while self.next_emit < self.next_frame {
                let emitted = self.emit_frame(self.next_emit)?;
                self.forward_emitted(&emitted, sink)?;
                self.next_emit += 1;
            }
        }

        // Every sample below the next frame to analyse has been consumed by
        // the analysis that produced it; the synthesis reads the frames, not
        // the samples. The drop is in interleaved samples to match
        // `pending_base`.
        let drop_to = self.next_frame * hop * channels;
        let skip = drop_to.saturating_sub(self.pending_base);
        if skip >= self.pending.len() {
            self.pending.clear();
        } else {
            self.pending.drain(..skip);
        }
        self.pending_base = drop_to;
        Ok(())
    }

    /// Forward only the slice of `emitted` belonging to the real unpadded
    /// stream `[pad .. pad + total_input_frames)` so leading padding and any
    /// trailing flush padding are stripped cleanly.
    fn forward_emitted<F>(&mut self, emitted: &[f32], sink: &mut F) -> Result<(), String>
    where
        F: FnMut(&[f32]) -> Result<(), String>,
    {
        let frame_count = emitted.len() / self.channels.max(1);
        let frame_start = self.emitted_padded_frames;
        let frame_end = frame_start.saturating_add(frame_count);
        self.emitted_padded_frames = frame_end;

        let real_start = self.pad;
        let real_end = self.pad.saturating_add(self.total_input_frames);
        let seg_start = frame_start.max(real_start);
        let seg_end = frame_end.min(real_end);
        if seg_start < seg_end {
            let lo = (seg_start - frame_start).saturating_mul(self.channels);
            let hi = (seg_end - frame_start).saturating_mul(self.channels);
            sink(&emitted[lo..hi])?;
        }
        Ok(())
    }

    /// Analyse one frame of every channel.
    fn analyse_frame(&mut self, frame: usize) {
        let n = self.policy.fft_size;
        let hop = self.policy.hop_size;
        let channels = self.channels.max(1);
        let bins = n / 2 + 1;
        // The stream position is an interleaved index to match `pending`.
        let available = self.pending_base + self.pending.len();
        let mut analysed = Vec::with_capacity(self.channels);
        for channel in 0..self.channels {
            let mut re = vec![0.0f64; n];
            let mut im = vec![0.0f64; n];
            for j in 0..n {
                let absolute = (frame * hop + j) * channels + channel;
                if absolute < available {
                    let index = absolute - self.pending_base;
                    re[j] = self.window[j] * f64::from(self.pending[index]);
                }
            }
            transform_in_place(&mut re, &mut im);
            analysed.push(FrameSpectrum {
                re: re[..bins].to_vec(),
                im: im[..bins].to_vec(),
            });
        }
        for (channel, spectrum) in analysed.into_iter().enumerate() {
            self.spectra[channel].push(spectrum);
        }
    }

    /// Emit one frame of every channel.
    fn emit_frame(&mut self, frame: usize) -> Result<Vec<f32>, String> {
        let n = self.policy.fft_size;
        let hop = self.policy.hop_size;
        let bins = n / 2 + 1;
        let half = self.policy.hpss_time_width / 2;
        let halo = ceil_div(n, hop).max(1);
        let keep = half.max(halo - 1);

        let drop_before = frame.saturating_sub(keep);
        let skip = drop_before.saturating_sub(self.spectra_base);
        for channel in self.spectra.iter_mut() {
            if skip >= channel.len() {
                channel.clear();
            } else {
                channel.drain(..skip);
            }
        }
        self.spectra_base = drop_before;

        let last = self.next_frame - 1;
        let first = frame.saturating_sub(half);
        let end = frame.saturating_add(half).min(last);
        let span = end + 1 - first;

        // The mid magnitudes of every held frame. The transform is linear, so
        // the mid signal's spectrum is the mean of the channel spectra and the
        // magnitude is read after that mean, exactly as the whole-file path
        // reads it; averaging the magnitudes instead would not be the mid.
        let mut mid = vec![vec![0.0f64; bins]; span];
        let channel_count = self.channels as f64;
        for (row, held) in (first..=end).enumerate() {
            for b in 0..bins {
                let mut re = 0.0;
                let mut im = 0.0;
                for channel in 0..self.channels {
                    let spectrum = &self.spectra[channel][held - self.spectra_base];
                    re += spectrum.re[b];
                    im += spectrum.im[b];
                }
                mid[row][b] = (re * re + im * im).sqrt() / channel_count;
            }
        }

        let mut harmonic = vec![0.0f64; bins];
        for b in 0..bins {
            let mut column = Vec::with_capacity(span);
            for row in 0..span {
                column.push(mid[row][b]);
            }
            let median = sliding_median(&column, self.policy.hpss_time_width);
            harmonic[b] = median[frame - first];
        }
        let percussive = {
            let row = frame - first;
            let median = sliding_median(&mid[row], self.policy.hpss_freq_width);
            median
        };
        let flatness = local_flatness(&mid[frame - first], bins, bins);

        let bin_hz = self.sample_rate as f64 / n as f64;
        let mut gains = vec![0.0f64; bins];
        for b in 0..bins {
            let band = band_weight(
                b as f64 * bin_hz,
                self.policy.voice_band_low_hz,
                self.policy.voice_band_high_hz,
            );
            let tonality = 1.0 - flatness[b];
            let centre = if self.channels > 1 {
                let left = &self.spectra[0][frame - self.spectra_base];
                let right = &self.spectra[1][frame - self.spectra_base];
                let diff = ((left.re[b] - right.re[b]) * (left.re[b] - right.re[b])
                    + (left.im[b] - right.im[b]) * (left.im[b] - right.im[b]))
                    .sqrt();
                let total = (left.re[b] * left.re[b] + left.im[b] * left.im[b]).sqrt()
                    + (right.re[b] * right.re[b] + right.im[b] * right.im[b]).sqrt();
                (1.0 - diff / (total + MAGNITUDE_FLOOR)).clamp(0.0, 1.0)
            } else {
                sharpen(
                    harmonic[b] / (harmonic[b] + percussive[b] + MAGNITUDE_FLOOR),
                    self.policy.mask_strength,
                )
            };
            let voice = voice_evidence(
                band,
                centre,
                tonality,
                self.policy.voice_center_weight,
                self.policy.voice_tonality_weight,
                self.policy.mask_strength,
            );
            gains[b] = stem_gain_for_policy(
                Stem::Vocals,
                &self.policy,
                b,
                self.sample_rate,
                harmonic[b],
                percussive[b],
                voice,
                flatness[b],
                1.0,
            );
        }

        let mut out = vec![0.0f32; hop * self.channels];
        let spectra = &self.spectra;
        let half_bins = n / 2;
        for channel in 0..self.channels {
            let spectrum = &spectra[channel][frame - self.spectra_base];
            let mut re = vec![0.0f64; n];
            let mut im = vec![0.0f64; n];
            for b in 0..bins {
                re[b] = spectrum.re[b] * gains[b];
                im[b] = spectrum.im[b] * gains[b];
            }
            for b in 1..=half_bins {
                re[n - b] = re[b];
                im[n - b] = -im[b];
            }
            inverse_transform_in_place(&mut re, &mut im);
            for j in 0..n {
                self.carry[channel][j] += self.window[j] * re[j];
                self.energy[channel][j] += self.window[j] * self.window[j];
            }
            for k in 0..hop {
                out[k * self.channels + channel] =
                    (self.carry[channel][k] / self.energy[channel][k].max(1.0e-8)) as f32;
            }
            // The carry and the energy behind it describe the same samples and
            // must travel together: rotating only the carry would leave every
            // later frame dividing one frame's window energy by another
            // frame's windowed sum.
            self.carry[channel].rotate_left(hop);
            self.energy[channel].rotate_left(hop);
            for j in (n - hop)..n {
                self.carry[channel][j] = 0.0;
                self.energy[channel][j] = 0.0;
            }
        }
        Ok(out)
    }
}