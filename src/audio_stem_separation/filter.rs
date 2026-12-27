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
    band_weight, local_flatness, sharpen, stem_gain, voice_evidence, SeparationPolicy, Stem,
};
use super::stft::{ceil_div, ifft_in_place, sliding_median, transform_in_place};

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
    window: Vec<f64>,
    /// The samples that arrived and have not yet been consumed by a frame.
    pending: Vec<f32>,
    /// The absolute index of `pending[0]` in the stream.
    pending_base: usize,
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
        Ok(VoiceIsolateFilter {
            policy: policy.clone(),
            channels,
            sample_rate,
            window: super::stft::window_samples(policy.window, policy.kaiser_beta, n),
            pending: Vec::new(),
            pending_base: 0,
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
    /// first frame: the frame itself plus the frames the harmonic median
    /// reads on both sides of it.
    pub fn latency_samples(&self) -> usize {
        let half = self.policy.hpss_time_width / 2;
        self.policy
            .fft_size
            .saturating_add(half.saturating_mul(self.policy.hop_size))
    }

    /// Estimate the peak resident bytes the live filter holds while processing
    /// a stream of up to `total_stft_frames` STFT frames.
    pub fn estimated_peak_bytes(
        policy: &SeparationPolicy,
        channels: usize,
        total_stft_frames: usize,
    ) -> u64 {
        let channels = channels.max(1) as u64;
        let fft = policy.fft_size as u64;
        let bins = (policy.fft_size / 2 + 1) as u64;
        let half = (policy.hpss_time_width / 2) as u64;
        let halo = ceil_div(policy.fft_size, policy.hop_size).max(1) as u64;
        let max_frames = (total_stft_frames.max(1)) as u64;
        // Held spectra cover at most `keep + half + 1` frames, bounded by the
        // actual total frames of the stream.
        let keep = half.max(halo.saturating_sub(1));
        let held_frames = keep.saturating_add(half).saturating_add(1).min(max_frames);
        let span_frames = (policy.hpss_time_width as u64).min(max_frames);
        // Each held frame stores f64 real + imaginary planes for every channel.
        let spectra_bytes = channels
            .saturating_mul(held_frames)
            .saturating_mul(bins)
            .saturating_mul(16);
        // `emit_frame` builds `mid[span][bins]` + harmonic/percussive/flatness/gains.
        let emit_scratch = span_frames
            .saturating_mul(bins)
            .saturating_mul(8)
            .saturating_add(bins.saturating_mul(6 * 8));
        // `carry`, `energy`, `window`, FFT buffers, and pending input block.
        let frame_buffers = channels
            .saturating_mul(fft.saturating_mul(2 * 8 + 4))
            .saturating_add(fft.saturating_mul(3 * 8));
        spectra_bytes
            .saturating_add(emit_scratch)
            .saturating_add(frame_buffers)
    }

    /// The latency in seconds at the sample rate the filter runs at.
    pub fn latency_seconds(&self) -> f64 {
        self.latency_samples() as f64 / self.sample_rate.max(1) as f64
    }

    /// Feed one block of the stream and return the samples it completed.
    pub fn push(&mut self, block: &[f32]) -> Result<Vec<f32>, String> {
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
        self.pending.extend_from_slice(block);
        self.run(false)
    }

    /// End the stream: analyse the frames the tail still forms and emit
    /// everything the filter is holding.
    pub fn flush(&mut self) -> Result<Vec<f32>, String> {
        if self.ended {
            return Ok(Vec::new());
        }
        self.ended = true;
        self.run(true)
    }

    /// Analyse the frames that are now complete and emit the frames whose
    /// median window has closed.
    fn run(&mut self, ended: bool) -> Result<Vec<f32>, String> {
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
            if available_samples == 0 {
                self.next_frame
            } else {
                ceil_div(available_samples, hop).max(self.next_frame)
            }
        } else if available_samples >= n {
            ((available_samples - n) / hop + 1).max(self.next_frame)
        } else {
            self.next_frame
        };
        while self.next_frame < target {
            self.analyse_frame(self.next_frame);
            self.next_frame += 1;
        }

        let mut out: Vec<f32> = Vec::new();
        loop {
            let frame = self.next_emit;
            if frame >= self.next_frame {
                break;
            }
            if !ended && frame.saturating_add(half) >= self.next_frame {
                break;
            }
            out.extend_from_slice(&self.emit_frame(frame)?);
            self.next_emit += 1;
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
        Ok(out)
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
            gains[b] = stem_gain(
                Stem::Vocals,
                harmonic[b],
                percussive[b],
                voice,
                flatness[b],
                self.policy.mask_strength,
                self.policy.residual_share,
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
            ifft_in_place(&mut re, &mut im);
            for j in 0..n {
                self.carry[channel][j] += self.window[j] * re[j];
                self.energy[channel][j] += self.window[j] * self.window[j];
            }
            for k in 0..hop {
                out[k * self.channels + channel] =
                    (self.carry[channel][k] / self.energy[channel][k].max(f64::MIN_POSITIVE))
                        as f32;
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