//! The stem masks: what makes a bin a voice, a music note, a drum hit, or
//! something left over.
//!
//! The separation is a spectral masking of one short-time Fourier transform.
//! Two medians split every bin into a harmonic component and a percussive
//! component, the classic harmonic-percussive separation: the median of a
//! bin's own magnitude over time keeps the pitches that sustain and drops the
//! hits that interrupt them, and the median of a frame's magnitudes across
//! frequency keeps the hits and drops the pitches. Nothing else in this file
//! guesses.
//!
//! Voice is then read out of the harmonic remainder with three cues that are
//! each a measurement rather than a constant. The first is the voice band, a
//! configurable range with raised-cosine edges. The second is the stereo
//! centre: how little of a bin differs between the left and the right
//! channel, which is what a front-anchored voice and a front-anchored mix
//! engineer both put there. The third is tonality, the local spectral
//! flatness of a bin against its neighbours, which separates a pitched
//! harmonic stack from noise. The weights of the centre and the tonality cue
//! are settings, and a mono input uses the harmonic share in place of the
//! centre because a mono file carries no side information to read.
//!
//! The four gains of one bin sum to one, so the four stems re-add to the
//! input: nothing is created, nothing is lost, and a stem is a real part of
//! the recording rather than a separate render of it.

use serde_json::{json, Map, Value};

use super::stft::{
    ceil_div, sliding_median, Spectrogram, StftPlan, WindowKind, R,
};

/// The magnitude floor every ratio in this module divides by, so a silent
/// bin produces a defined answer instead of a division by zero.
const MAGNITUDE_FLOOR: f64 = 1e-30;

/// The stem names the operation writes and the settings and controls name.
pub const STEM_CHOICES: &[&str] = &["vocals", "music", "drums", "residual"];

/// One of the four stems a separation produces.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stem {
    Vocals,
    Music,
    Drums,
    Residual,
}

impl Stem {
    /// Resolve a stem from its name.
    pub fn from_name(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "vocal" | "vocals" | "voice" | "voices" | "dialogue" | "dialog" => Ok(Self::Vocals),
            "music" | "harmonic" | "harmonics" | "instrumental" => Ok(Self::Music),
            "drum" | "drums" | "percussion" | "percussive" => Ok(Self::Drums),
            "residual" | "sfx" | "effects" | "leftover" => Ok(Self::Residual),
            other => Err(format!(
                "Unsupported stem {other:?}; supported stems: {}",
                STEM_CHOICES.join(", ")
            )),
        }
    }

    /// The name this stem reports in results and status output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Vocals => "vocals",
            Self::Music => "music",
            Self::Drums => "drums",
            Self::Residual => "residual",
        }
    }

    /// Every stem, in status order.
    pub const ALL: [Self; 4] = [Self::Vocals, Self::Music, Self::Drums, Self::Residual];
}

/// The separation settings one run uses, already validated.
#[derive(Debug, Clone)]
pub struct SeparationPolicy {
    /// The transform length one frame covers.
    pub fft_size: usize,
    /// The step between the starts of two frames.
    pub hop_size: usize,
    /// The window family every frame uses.
    pub window: WindowKind,
    /// The shape parameter of the Kaiser window.
    pub kaiser_beta: f64,
    /// How hard the masks are driven. One is the plain measurement; larger
    /// values push every mask toward a hard separation.
    pub mask_strength: f64,
    /// How many frames the harmonic median reads at once.
    pub hpss_time_width: usize,
    /// How many bins the percussive median reads at once.
    pub hpss_freq_width: usize,
    /// The lowest frequency the voice cue covers.
    pub voice_band_low_hz: f64,
    /// The highest frequency the voice cue covers.
    pub voice_band_high_hz: f64,
    /// How much the stereo centre contributes to the voice cue.
    pub voice_center_weight: f64,
    /// How much tonality contributes to the voice cue.
    pub voice_tonality_weight: f64,
    /// How much of the non-voice, non-percussive remainder the residual stem
    /// takes. One sends every noise-like bin to the residual stem.
    pub residual_share: f64,
}

impl SeparationPolicy {
    /// The analysis plan this policy analyses with.
    pub fn plan(&self) -> StftPlan {
        StftPlan {
            fft_size: self.fft_size,
            hop_size: self.hop_size,
            window: self.window,
            kaiser_beta: self.kaiser_beta,
        }
    }
}

/// One separation: the spectra of every channel and the four evidence maps
/// every stem gain is read from.
pub struct Separation {
    policy: SeparationPolicy,
    sample_rate: u32,
    channels: usize,
    frames: usize,
    bins: usize,
    spectra: Vec<Spectrogram>,
    /// The harmonic component of every bin.
    harmonic: Vec<f32>,
    /// The percussive component of every bin.
    percussive: Vec<f32>,
    /// The voice evidence of every bin.
    voice: Vec<f32>,
    /// The local spectral flatness of every bin, one being noise-like.
    flatness: Vec<f32>,
}

/// Push a measurement in `[0, 1]` toward a hard separation.
///
/// `strength` of one leaves the measurement alone; larger values drive it
/// toward the nearer end, which is what makes a soft mask behave like a hard
/// one without ever crossing it. Evaluated in log-odds form
/// `1 / (1 + exp(strength * ln((1 - x) / x)))` so arbitrarily large finite
/// `strength` smoothly approaches a hard decision boundary at `0.5` without
/// `0 / 0` underflow.
pub fn sharpen(value: f64, strength: f64) -> f64 {
    let x = value.clamp(0.0, 1.0);
    if x <= 0.0 {
        return 0.0;
    }
    if x >= 1.0 {
        return 1.0;
    }
    if strength <= 0.0 {
        return x;
    }
    if (x - 0.5).abs() == 0.0 {
        return 0.5;
    }
    let logit = ((1.0 - x) / x).ln();
    let z = strength * logit;
    if z > 709.0 {
        0.0
    } else if z < -709.0 {
        1.0
    } else {
        1.0 / (1.0 + z.exp())
    }
}

/// The raised-cosine weight one frequency carries inside the voice band.
///
/// The band edges are not cliffs: a bin rolls up from zero over a tenth of
/// the band below its low edge - or over the whole distance from DC when the
/// band starts closer to it than a tenth of the band - and rolls back down
/// over a tenth of the band above its high edge, so a voice at the edge of
/// the band is not cut in half by the mask.
pub fn band_weight(frequency: f64, low: f64, high: f64) -> f64 {
    let tenth = ((high - low) * 0.1).max(f64::from(f64::EPSILON));
    let rise_edge = tenth.min(low).max(f64::from(f64::EPSILON));
    let rise = ((frequency - (low - rise_edge)) / rise_edge).clamp(0.0, 1.0);
    let fall = (((high + tenth) - frequency) / tenth).clamp(0.0, 1.0);
    let s = (std::f64::consts::FRAC_PI_2 * rise).sin();
    let t = (std::f64::consts::FRAC_PI_2 * fall).sin();
    s * s * t * t
}

/// The spectral flatness of every frame of one channel, one entry per bin.
///
/// Flatness is the geometric mean of a bin's neighbourhood power over its
/// arithmetic mean: one for noise, near zero for a pitched signal whose power
/// sits in a handful of bins. A neighbourhood that carries no power at all
/// reads as zero flatness: silence is not noise. Callers pass the frame's own
/// bin count as the span, so a tone's leakage tail - which a narrow window
/// reads as smooth and therefore flat - cannot masquerade as noise beside the
/// bins that carry it. Prefix sums make the neighbourhood a two-subtraction
/// read at every bin, so the estimator costs one pass over the frame rather
/// than one per bin.
pub fn local_flatness(magnitudes: &[f64], bins: usize, span: usize) -> Vec<f64> {
    let frames = magnitudes.len() / bins;
    let mut out = vec![0.0f64; magnitudes.len()];
    let mut power = vec![0.0f64; bins];
    let mut log_power = vec![0.0f64; bins];
    for frame in 0..frames {
        let row = frame * bins;
        for b in 0..bins {
            let m = magnitudes[row + b].max(0.0);
            power[b] = m * m;
            log_power[b] = power[b].max(MAGNITUDE_FLOOR).ln();
        }
        let mut prefix_power = vec![0.0f64; bins + 1];
        let mut prefix_log = vec![0.0f64; bins + 1];
        for b in 0..bins {
            prefix_power[b + 1] = prefix_power[b] + power[b];
            prefix_log[b + 1] = prefix_log[b] + log_power[b];
        }
        for b in 0..bins {
            let lo = b.saturating_sub(span);
            let hi = (b + span + 1).min(bins);
            let count = (hi - lo) as f64;
            let sum_power = prefix_power[hi] - prefix_power[lo];
            let sum_log = prefix_log[hi] - prefix_log[lo];
            let geometric = (sum_log / count).exp();
            let arithmetic = sum_power / count;
            out[row + b] = if arithmetic > 0.0 {
                (geometric / arithmetic).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
    out
}

impl Separation {
    /// Analyse one interleaved buffer into the four evidence maps.
    ///
    /// `channels` is the channel count of `interleaved`. Every channel is
    /// transformed on its own so each stem can be written back at the width
    /// the source arrived; the harmonic and percussive components are read
    /// from the mid of the channels, which is where a front-anchored mix
    /// places both. `workers` bounds how many frames are worked on at once;
    /// the result does not depend on it.
    pub fn analyse(
        interleaved: &[f32],
        channels: usize,
        sample_rate: u32,
        policy: &SeparationPolicy,
        workers: usize,
    ) -> R<Separation> {
        let channels = channels.max(1);
        if interleaved.len() % channels != 0 {
            return Err(format!(
                "audio_stem_separation: {} samples are not a whole number of {}-channel frames",
                interleaved.len(),
                channels
            ));
        }
        let frames_per_channel = interleaved.len() / channels;
        if frames_per_channel == 0 {
            return Err("audio_stem_separation: the input carries no audio frames".to_owned());
        }

        let mut spectra = Vec::with_capacity(channels);
        for channel in 0..channels {
            spectra.push(Spectrogram::analyse_channel(
                interleaved,
                channel,
                channels,
                &policy.plan(),
                workers,
            ));
        }

        let frames = spectra[0].frames;
        let bins = spectra[0].bins;
        let fft_size = spectra[0].fft_size;

        // The mid spectrum is the mean of the channel spectra: the transform
        // is linear, so no third analysis is needed to read it.
        let mut mid = vec![0.0f64; frames * bins];
        for frame in 0..frames {
            for b in 0..bins {
                let row = frame * bins + b;
                let mut re = 0.0;
                let mut im = 0.0;
                for spectrum in &spectra {
                    re += spectrum.re[row];
                    im += spectrum.im[row];
                }
                mid[row] = (re * re + im * im).sqrt() / (channels as f64);
            }
        }

        let harmonic_f64 = median_harmonic(&mid, frames, bins, policy.hpss_time_width, workers);
        let percussive_f64 = median_percussive(&mid, frames, bins, policy.hpss_freq_width, workers);
        let flatness_f64 = local_flatness(&mid, bins, bins);
        // Release `mid` before allocating the voice and f32 evidence planes so
        // the peak working set never holds `mid` alongside the f32 copies.
        drop(mid);

        let bin_hz = sample_rate as f64 / fft_size as f64;
        let mut voice = vec![0.0f32; frames * bins];
        for frame in 0..frames {
            for b in 0..bins {
                let row = frame * bins + b;
                let band = band_weight(
                    b as f64 * bin_hz,
                    policy.voice_band_low_hz,
                    policy.voice_band_high_hz,
                );
                let tonality = 1.0 - flatness_f64[row];
                let centre = if channels > 1 {
                    stereo_centre(&spectra, channels, frame, b)
                } else {
                    let h = harmonic_f64[row];
                    let p = percussive_f64[row];
                    sharpen(h / (h + p + MAGNITUDE_FLOOR), policy.mask_strength)
                };
                voice[row] = voice_evidence(
                    band,
                    centre,
                    tonality,
                    policy.voice_center_weight,
                    policy.voice_tonality_weight,
                    policy.mask_strength,
                ) as f32;
            }
        }

        // Convert each f64 evidence plane to f32 and release the f64 source
        // immediately so peak memory never exceeds 4 f64 planes at once.
        let harmonic = to_f32(&harmonic_f64);
        drop(harmonic_f64);
        let percussive = to_f32(&percussive_f64);
        drop(percussive_f64);
        let flatness = to_f32(&flatness_f64);
        drop(flatness_f64);

        Ok(Separation {
            policy: policy.clone(),
            sample_rate,
            channels,
            frames,
            bins,
            spectra,
            harmonic,
            percussive,
            voice,
            flatness,
        })
    }

    /// The channel count every stem is written at.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The sample rate the separation reads at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// How many frames the analysis produced.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// How many positive-frequency bins one frame carries.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// The length one stem renders to, before it is trimmed to the input.
    pub fn synthesis_length(&self) -> usize {
        (self.frames.saturating_sub(1)) * self.spectra[0].hop_size + self.spectra[0].fft_size
    }

    /// The gain one stem gives one bin.
    ///
    /// The four stems' gains at one bin sum to one, so re-adding the four
    /// stems returns the input.
    pub fn gain(&self, stem: Stem, frame: usize, bin: usize) -> f64 {
        let row = frame * self.bins + bin;
        stem_gain(
            stem,
            f64::from(self.harmonic[row]),
            f64::from(self.percussive[row]),
            f64::from(self.voice[row]),
            f64::from(self.flatness[row]),
            self.policy.mask_strength,
            self.policy.residual_share,
        )
    }

    /// Render one stem of every channel, interleaved, trimmed to `limit_frames`
    /// samples per channel using bounded chunked synthesis so no full-length
    /// `f64` channel vectors are allocated.
    pub fn render_trimmed(&self, stem: Stem, limit_frames: usize, workers: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; limit_frames.saturating_mul(self.channels)];
        let chunk_frames = workers.max(1).saturating_mul(32);
        for (channel_idx, spectrum) in self.spectra.iter().enumerate() {
            spectrum.resynth_chunked(
                |frame, bin| self.gain(stem, frame, bin),
                workers,
                chunk_frames,
                |out_start, local| {
                    if out_start >= limit_frames {
                        return;
                    }
                    let count = local.len().min(limit_frames - out_start);
                    for i in 0..count {
                        out[(out_start + i) * self.channels + channel_idx] = local[i] as f32;
                    }
                },
            );
        }
        out
    }

    /// Stream one stem of every channel, interleaved, trimmed to `limit_frames`
    /// samples per channel into `sink` in bounded waves so neither a full-length
    /// interleaved PCM buffer nor a full-length container buffer is ever
    /// allocated in memory.
    pub fn render_trimmed_chunked<F>(
        &self,
        stem: Stem,
        limit_frames: usize,
        workers: usize,
        mut sink: F,
    ) -> R<()>
    where
        F: FnMut(&[f32]) -> R<()>,
    {
        if limit_frames == 0 || self.channels == 0 || self.spectra.is_empty() {
            return Ok(());
        }
        let hop = self.spectra[0].hop_size;
        let total = self.synthesis_length();
        let chunk_frames = workers.max(1).saturating_mul(32);
        let mut wave_interleaved: Vec<f32> = Vec::new();
        let mut wave_start = 0usize;
        while wave_start < self.frames {
            let wave_out_start = wave_start * hop;
            if wave_out_start >= limit_frames {
                break;
            }
            let wave_end = (wave_start + chunk_frames).min(self.frames);
            let wave_out_end = if wave_end == self.frames {
                total
            } else {
                wave_end * hop
            };
            let clamped_end = wave_out_end.min(limit_frames);
            let wave_len = clamped_end - wave_out_start;
            wave_interleaved.clear();
            wave_interleaved.resize(wave_len.saturating_mul(self.channels), 0.0f32);
            for (channel_idx, spectrum) in self.spectra.iter().enumerate() {
                spectrum.resynth_wave(
                    |frame, bin| self.gain(stem, frame, bin),
                    wave_start,
                    wave_end,
                    workers,
                    |out_start, local| {
                        if out_start >= clamped_end {
                            return;
                        }
                        let count = local.len().min(clamped_end - out_start);
                        let rel_base = out_start.saturating_sub(wave_out_start);
                        for i in 0..count {
                            wave_interleaved[(rel_base + i) * self.channels + channel_idx] =
                                local[i] as f32;
                        }
                    },
                );
            }
            sink(&wave_interleaved)?;
            wave_start = wave_end;
        }
        Ok(())
    }

    /// Render one stem of every channel, interleaved.
    pub fn render(&self, stem: Stem, workers: usize) -> Vec<f32> {
        self.render_trimmed(stem, self.synthesis_length(), workers)
    }

    /// The measured peak and RMS levels of every stem, computed directly from
    /// bounded chunked synthesis without materialising any full-length stem
    /// buffer in memory.
    pub fn stem_levels(&self, workers: usize) -> Vec<(Stem, f64, f64)> {
        let total_samples = self.synthesis_length().saturating_mul(self.channels).max(1);
        let chunk_frames = workers.max(1).saturating_mul(32);
        Stem::ALL
            .iter()
            .map(|stem| {
                let mut peak = 0.0f64;
                let mut sum_sq = 0.0f64;
                for spectrum in &self.spectra {
                    spectrum.resynth_chunked(
                        |frame, bin| self.gain(*stem, frame, bin),
                        workers,
                        chunk_frames,
                        |_out_start, local| {
                            for &v in local {
                                let sample = f64::from(v as f32);
                                peak = peak.max(sample.abs());
                                sum_sq += sample * sample;
                            }
                        },
                    );
                }
                let rms = (sum_sq / (total_samples as f64)).sqrt();
                (*stem, peak, rms)
            })
            .collect()
    }

    /// The measured configuration of this separation, for a status report.
    pub fn report(&self) -> Value {
        let mut policy = Map::new();
        policy.insert("fft_size".into(), json!(self.spectra[0].fft_size));
        policy.insert("hop_size".into(), json!(self.spectra[0].hop_size));
        policy.insert("window".into(), json!(self.policy.window.name()));
        policy.insert("kaiser_beta".into(), json!(self.policy.kaiser_beta));
        policy.insert("mask_strength".into(), json!(self.policy.mask_strength));
        policy.insert("hpss_time_width".into(), json!(self.policy.hpss_time_width));
        policy.insert("hpss_freq_width".into(), json!(self.policy.hpss_freq_width));
        policy.insert("voice_band_low_hz".into(), json!(self.policy.voice_band_low_hz));
        policy.insert("voice_band_high_hz".into(), json!(self.policy.voice_band_high_hz));
        policy.insert("voice_center_weight".into(), json!(self.policy.voice_center_weight));
        policy.insert(
            "voice_tonality_weight".into(),
            json!(self.policy.voice_tonality_weight),
        );
        policy.insert("residual_share".into(), json!(self.policy.residual_share));
        let mut state = Map::new();
        state.insert("channels".into(), json!(self.channels));
        state.insert("frames".into(), json!(self.frames));
        state.insert("bins".into(), json!(self.bins));
        state.insert("sample_rate".into(), json!(self.sample_rate));
        state.insert("synthesis_length".into(), json!(self.synthesis_length()));
        json!({ "policy": policy, "state": state })
    }
}

/// The voice evidence one bin carries, from the measurements of it.
///
/// `centre` is the stereo centring of the bin, or - for a mono input, which
/// carries no side information - the harmonic share of it. `tonality` is one
/// minus the local spectral flatness. The two weights decide how much of the
/// cue is the centre and how much is tonality; with both weights zero the cue
/// is the band alone.
pub fn voice_evidence(
    band: f64,
    centre: f64,
    tonality: f64,
    center_weight: f64,
    tonality_weight: f64,
    mask_strength: f64,
) -> f64 {
    let total = center_weight + tonality_weight;
    if total <= 0.0 {
        return band;
    }
    let mixed = (center_weight * centre + tonality_weight * tonality) / total;
    sharpen(mixed, mask_strength) * band
}

/// The gain one stem gives one bin, from the four measurements of it.
///
/// The four stems' gains at one bin sum to one, so re-adding the four stems
/// returns the input.
pub fn stem_gain(
    stem: Stem,
    harmonic: f64,
    percussive: f64,
    voice: f64,
    flatness: f64,
    mask_strength: f64,
    residual_share: f64,
) -> f64 {
    let drum_share = sharpen(
        percussive / (percussive + harmonic + MAGNITUDE_FLOOR),
        mask_strength,
    );
    let harmonic_share = 1.0 - drum_share;
    let voice_share = voice.clamp(0.0, 1.0);
    let residual_evidence = flatness.clamp(0.0, 1.0);
    match stem {
        Stem::Drums => drum_share,
        Stem::Vocals => harmonic_share * voice_share,
        Stem::Music => {
            harmonic_share * (1.0 - voice_share) * (1.0 - residual_share * residual_evidence)
        }
        Stem::Residual => {
            harmonic_share * (1.0 - voice_share) * residual_share * residual_evidence
        }
    }
}

fn to_f32(source: &[f64]) -> Vec<f32> {
    source.iter().map(|v| *v as f32).collect()
}

/// The harmonic component: the median of every bin's own magnitude over time.
///
/// Processes bins in bounded frequency strips across `workers` so scratch
/// memory stays proportional to one strip rather than duplicating the entire
/// `(frames, bins)` plane.
fn median_harmonic(
    magnitudes: &[f64],
    frames: usize,
    bins: usize,
    width: usize,
    workers: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; frames * bins];
    let workers = workers.clamp(1, bins.max(1));
    let strip_bins = workers.saturating_mul(16).min(bins).max(1);
    let mut strip_start = 0usize;
    while strip_start < bins {
        let strip_end = (strip_start + strip_bins).min(bins);
        let strip_len = strip_end - strip_start;
        let strip_workers = workers.min(strip_len).max(1);
        let block = ceil_div(strip_len, strip_workers).max(1);
        std::thread::scope(|scope| {
            let mut handles = Vec::with_capacity(strip_workers);
            let mut start = strip_start;
            while start < strip_end {
                let end = (start + block).min(strip_end);
                handles.push(scope.spawn(move || {
                    let mut column = Vec::with_capacity(frames);
                    let mut block_out = Vec::with_capacity((end - start) * frames);
                    for b in start..end {
                        column.clear();
                        for frame in 0..frames {
                            column.push(magnitudes[frame * bins + b]);
                        }
                        let median = sliding_median(&column, width);
                        block_out.extend_from_slice(&median);
                    }
                    (start, block_out)
                }));
                start = end;
            }
            for handle in handles {
                if let Ok((start, block_out)) = handle.join() {
                    for (offset, value) in block_out.into_iter().enumerate() {
                        let bin = start + offset / frames;
                        let frame = offset % frames;
                        out[frame * bins + bin] = value;
                    }
                }
            }
        });
        strip_start = strip_end;
    }
    out
}

/// The percussive component: the median of every frame's magnitudes across
/// frequency.
fn median_percussive(
    magnitudes: &[f64],
    frames: usize,
    bins: usize,
    width: usize,
    workers: usize,
) -> Vec<f64> {
    let mut out = vec![0.0f64; frames * bins];
    let workers = workers.clamp(1, frames.max(1));
    let block = ceil_div(frames, workers).max(1);
    std::thread::scope(|scope| {
        let mut handles = Vec::with_capacity(workers);
        // Each worker owns a disjoint run of frames, so the rows it writes are
        // a disjoint slice of the result and no lock is ever taken.
        let mut rest = &mut out[..];
        let mut start = 0usize;
        while start < frames {
            let end = (start + block).min(frames);
            let len = (end - start) * bins;
            let (head, tail) = rest.split_at_mut(len);
            rest = tail;
            handles.push(scope.spawn(move || {
                for (offset, frame) in (start..end).enumerate() {
                    let row = offset * bins;
                    let median =
                        sliding_median(&magnitudes[frame * bins..frame * bins + bins], width);
                    head[row..row + bins].copy_from_slice(&median);
                }
            }));
            start = end;
        }
        for handle in handles {
            let _ = handle.join();
        }
    });
    out
}

/// How centred one bin is: how little of it differs between the channels.
///
/// A bin present equally in both channels reads as one; a bin that only one
/// channel carries reads as zero. A mono input has no side information and
/// is handled by the caller.
fn stereo_centre(spectra: &[Spectrogram], channels: usize, frame: usize, bin: usize) -> f64 {
    let row = frame * spectra[0].bins + bin;
    let left = &spectra[0];
    let right = &spectra[1.min(channels - 1)];
    let left_re = left.re[row];
    let left_im = left.im[row];
    let right_re = right.re[row];
    let right_im = right.im[row];
    let diff = ((left_re - right_re) * (left_re - right_re)
        + (left_im - right_im) * (left_im - right_im))
        .sqrt();
    let total = (left_re * left_re + left_im * left_im).sqrt()
        + (right_re * right_re + right_im * right_im).sqrt();
    (1.0 - diff / (total + MAGNITUDE_FLOOR)).clamp(0.0, 1.0)
}

/// The plan the settings and the controls describe, with every bound this
/// module enforces applied.
pub fn validate_policy(
    fft_size: usize,
    hop_size: usize,
    window: WindowKind,
    kaiser_beta: f64,
    mask_strength: f64,
    hpss_time_width: usize,
    hpss_freq_width: usize,
    voice_band_low_hz: f64,
    voice_band_high_hz: f64,
    voice_center_weight: f64,
    voice_tonality_weight: f64,
    residual_share: f64,
    sample_rate: u32,
) -> R<SeparationPolicy> {
    if fft_size < 2 {
        return Err(format!(
            "audio_stem_separation: fft_size must be at least 2, got {fft_size}"
        ));
    }
    if hop_size < 1 || hop_size > fft_size {
        return Err(format!(
            "audio_stem_separation: hop_size must be between 1 and the fft_size of {fft_size}, got {hop_size}"
        ));
    }
    // Mathematically required: the Kaiser shape parameter beta >= 0 controls
    // sidelobe attenuation; negative beta is undefined. No upper cap is
    // imposed because window evaluation uses the exponentially scaled Bessel
    // function exp(-x) * I0(x), which stays finite for all finite beta >= 0.
    if !kaiser_beta.is_finite() || kaiser_beta < 0.0 {
        return Err(format!(
            "audio_stem_separation: kaiser_beta must be a finite value of at least 0, got {kaiser_beta}"
        ));
    }
    // Mathematically required: the sharpening exponent must be strictly
    // positive and finite. No upper cap is imposed because sharpen() evaluates
    // the mask in log-odds form and converges cleanly to a hard decision
    // boundary for arbitrarily large finite values.
    if !mask_strength.is_finite() || mask_strength <= 0.0 {
        return Err(format!(
            "audio_stem_separation: mask_strength must be a finite value above zero, got {mask_strength}"
        ));
    }
    // Mathematically required: a centred sliding median needs an odd positive
    // count so it spans symmetric left and right half-windows around each
    // frame. No upper cap is imposed; sliding_median clamps the active window
    // to the signal length.
    if hpss_time_width < 1 || hpss_time_width % 2 == 0 {
        return Err(format!(
            "audio_stem_separation: hpss_time_width must be an odd positive count, got {hpss_time_width}"
        ));
    }
    // Mathematically required: a centred sliding median needs an odd positive
    // count so it spans symmetric low and high half-windows around each bin.
    // No upper cap is imposed; sliding_median clamps the active window to the
    // available bin count.
    if hpss_freq_width < 1 || hpss_freq_width % 2 == 0 {
        return Err(format!(
            "audio_stem_separation: hpss_freq_width must be an odd positive count, got {hpss_freq_width}"
        ));
    }
    if !voice_band_low_hz.is_finite() || voice_band_low_hz < 0.0 {
        return Err(format!(
            "audio_stem_separation: voice_band_low_hz must be at least zero, got {voice_band_low_hz}"
        ));
    }
    if !voice_band_high_hz.is_finite() || voice_band_high_hz <= voice_band_low_hz {
        return Err(format!(
            "audio_stem_separation: voice_band_high_hz must be above voice_band_low_hz of {voice_band_low_hz}, got {voice_band_high_hz}"
        ));
    }
    // A saved default is validated with no signal to read, so a sample rate of
    // zero means the rate bound is not yet known and is checked when the
    // separation runs against a real input. A band edge above the rate can
    // never engage; one between Nyquist and the rate leaves the band open at
    // the top, which a saved default is allowed to carry.
    if sample_rate > 0 {
        let rate = sample_rate as f64;
        if voice_band_high_hz > rate {
            return Err(format!(
                "audio_stem_separation: voice_band_high_hz of {voice_band_high_hz} is above the {rate} Hz sample rate of the input"
            ));
        }
    }
    if !voice_center_weight.is_finite() || voice_center_weight < 0.0 {
        return Err(format!(
            "audio_stem_separation: voice_center_weight must be at least zero, got {voice_center_weight}"
        ));
    }
    if !voice_tonality_weight.is_finite() || voice_tonality_weight < 0.0 {
        return Err(format!(
            "audio_stem_separation: voice_tonality_weight must be at least zero, got {voice_tonality_weight}"
        ));
    }
    if !residual_share.is_finite() || residual_share < 0.0 || residual_share > 1.0 {
        return Err(format!(
            "audio_stem_separation: residual_share must be between zero and one, got {residual_share}"
        ));
    }
    Ok(SeparationPolicy {
        fft_size,
        hop_size,
        window,
        kaiser_beta,
        mask_strength,
        hpss_time_width,
        hpss_freq_width,
        voice_band_low_hz,
        voice_band_high_hz,
        voice_center_weight,
        voice_tonality_weight,
        residual_share,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn policy() -> SeparationPolicy {
        SeparationPolicy {
            fft_size: 512,
            hop_size: 128,
            window: WindowKind::Hann,
            kaiser_beta: 0.0,
            mask_strength: 1.0,
            hpss_time_width: 5,
            hpss_freq_width: 5,
            voice_band_low_hz: 120.0,
            voice_band_high_hz: 6_000.0,
            voice_center_weight: 1.0,
            voice_tonality_weight: 1.0,
            residual_share: 1.0,
        }
    }

    fn tone(rate: u32, frames: usize, channels: usize, freq: f64) -> Vec<f32> {
        let mut out = Vec::with_capacity(frames * channels);
        for i in 0..frames {
            let t = i as f64 / rate as f64;
            let v = (std::f64::consts::TAU * freq * t).sin() as f32 * 0.5;
            for _ in 0..channels {
                out.push(v);
            }
        }
        out
    }

    #[test]
    fn sharpen_is_the_identity_at_one_and_moves_toward_the_ends_above_it() {
        assert!((sharpen(0.3, 1.0) - 0.3).abs() < 1e-12);
        assert!(sharpen(0.3, 4.0) < 0.3);
        assert!(sharpen(0.7, 4.0) > 0.7);
        assert_eq!(sharpen(0.0, 4.0), 0.0);
        assert_eq!(sharpen(1.0, 4.0), 1.0);
        // Large finite strengths approach a hard boundary at 0.5 without NaN.
        for strength in [1_000.0, 5_000.0, 1_000_000.0] {
            let low = sharpen(0.4, strength);
            let high = sharpen(0.6, strength);
            assert!(low.is_finite() && (0.0..1e-100).contains(&low), "strength={strength}: {low}");
            assert_eq!(sharpen(0.5, strength), 0.5);
            assert!(
                high.is_finite() && (1.0 - high).abs() < 1e-100,
                "strength={strength}: {high}"
            );
        }
    }

    #[test]
    fn band_weight_is_one_inside_the_band_and_zero_outside() {
        assert!((band_weight(1_000.0, 120.0, 6_000.0) - 1.0).abs() < 1e-9);
        assert!(band_weight(0.0, 120.0, 6_000.0) < 1e-9);
        assert!(band_weight(20_000.0, 120.0, 6_000.0) < 1e-9);
    }

    #[test]
    fn the_four_stem_gains_of_one_bin_sum_to_one() {
        let input = tone(8_000, 4_096, 2, 440.0);
        let separation =
            Separation::analyse(&input, 2, 8_000, &policy(), 2).expect("analysis");
        for frame in 0..separation.frames() {
            for bin in 0..separation.bins() {
                let total: f64 = Stem::ALL
                    .iter()
                    .map(|stem| separation.gain(*stem, frame, bin))
                    .sum();
                assert!(
                    (total - 1.0).abs() < 1e-9,
                    "frame {frame} bin {bin} sums to {total}"
                );
            }
        }
    }

    #[test]
    fn a_centred_tone_reads_as_voice_and_a_panned_one_does_not() {
        let rate = 8_000u32;
        let frames = 4_096usize;
        let fft = 512usize;
        let bin_of = |freq: f64| (freq / (rate as f64 / fft as f64)).round() as usize;
        let target = bin_of(440.0);
        let frame = frames / 2 / 128;

        let centred = tone(rate, frames, 2, 440.0);
        let separation = Separation::analyse(&centred, 2, rate, &policy(), 2).expect("analysis");
        let centred_voice = separation.gain(Stem::Vocals, frame, target);
        assert!(
            centred_voice > 0.5,
            "a centred in-band tone read as only {centred_voice} voice"
        );

        let mut panned = Vec::with_capacity(frames * 2);
        for i in 0..frames {
            let t = i as f64 / rate as f64;
            let v = (std::f64::consts::TAU * 440.0 * t).sin() as f32 * 0.5;
            panned.push(v);
            panned.push(0.0);
        }
        let panned_separation =
            Separation::analyse(&panned, 2, rate, &policy(), 2).expect("analysis");
        let panned_voice = panned_separation.gain(Stem::Vocals, frame, target);
        assert!(
            panned_voice < centred_voice,
            "a side-only tone read as {panned_voice} voice against a centred {centred_voice}"
        );
    }

    #[test]
    fn a_flat_input_reads_as_noise_and_a_toned_one_does_not() {
        let rate = 8_000u32;
        let frames = 8_000usize;
        let mut noise = Vec::with_capacity(frames);
        let mut state = 0x2545_F491_u32;
        for _ in 0..frames {
            state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
            noise.push(((state >> 8) as f32 / 8_388_608.0) - 1.0);
        }
        let mean_flatness = |separation: &Separation| {
            let row = separation.frames() / 2 * separation.bins();
            (0..separation.bins())
                .map(|b| f64::from(separation.flatness[row + b]))
                .sum::<f64>()
                / separation.bins() as f64
        };
        let noisy = Separation::analyse(&noise, 1, rate, &policy(), 2).expect("analysis");
        let toned =
            Separation::analyse(&tone(rate, frames, 1, 440.0), 1, rate, &policy(), 2)
                .expect("analysis");
        let noise_flat = mean_flatness(&noisy);
        let tone_flat = mean_flatness(&toned);
        assert!(
            noise_flat > tone_flat,
            "noise flatness {noise_flat} did not exceed tone flatness {tone_flat}"
        );
    }

    #[test]
    fn validate_policy_enforces_every_bound() {
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_ok());
        // No artificial upper caps on kaiser_beta, mask_strength, or odd HPSS widths.
        assert!(validate_policy(512, 128, WindowKind::Kaiser, 500.0, 5_000.0, 5_001, 5_001, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_ok());
        assert!(validate_policy(1, 1, WindowKind::Hann, 0.0, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 0, WindowKind::Hann, 0.0, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 513, WindowKind::Hann, 0.0, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Kaiser, -0.1, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Kaiser, f64::INFINITY, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 0.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, f64::NAN, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 1.0, 4, 5, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 1.0, 5, 4_096, 120.0, 6_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 1.0, 5, 5, 6_000.0, 120.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 1.0, 5, 5, 120.0, 9_000.0, 1.0, 1.0, 1.0, 8_000).is_err());
        assert!(validate_policy(512, 128, WindowKind::Hann, 0.0, 1.0, 5, 5, 120.0, 6_000.0, 1.0, 1.0, 1.5, 8_000).is_err());
    }

    #[test]
    fn stem_names_resolve_and_reject() {
        assert_eq!(Stem::from_name("VOCALS").unwrap(), Stem::Vocals);
        assert_eq!(Stem::from_name("dialogue").unwrap(), Stem::Vocals);
        assert_eq!(Stem::from_name("percussive").unwrap(), Stem::Drums);
        assert_eq!(Stem::from_name("sfx").unwrap(), Stem::Residual);
        assert!(Stem::from_name("bass").is_err());
    }
}