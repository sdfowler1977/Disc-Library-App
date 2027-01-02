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

use std::collections::VecDeque;

use serde_json::{json, Map, Value};

use super::stft::{
    ceil_div, fft_worker_scratch_bytes, inverse_transform_in_place, padded_stft_frames,
    repetition_analysis, sliding_median, transform_in_place, window_samples, Spectrogram, StftPlan,
    StreamingRepetitionAccumulator, WindowKind, R,
};

/// The magnitude floor every ratio in this module divides by, so a silent
/// bin produces a defined answer instead of a division by zero.
const MAGNITUDE_FLOOR: f64 = 1e-30;

/// Informational reconstruction tolerance: the sum of a full stem partition
/// returns the unclipped mixture within this peak absolute sample difference.
pub const RECONSTRUCTION_TOLERANCE: f64 = 1.0e-3;

/// Supported stem separation modes.
pub const STEM_MODE_CHOICES: &[&str] = &["four_stem", "five_stem"];

/// The four-stem layout (default, backward compatible).
pub const FOUR_STEM_CHOICES: &[&str] = &["vocals", "music", "drums", "residual"];

/// The five-stem layout (vocals, instrumental complement, drums, bass, other).
pub const FIVE_STEM_CHOICES: &[&str] = &["vocals", "instrumental", "drums", "bass", "other"];

/// All stem names accepted across four-stem and five-stem modes.
pub const STEM_CHOICES: &[&str] = &[
    "vocals",
    "music",
    "drums",
    "residual",
    "instrumental",
    "bass",
    "other",
];

/// Stem layout mode for separation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StemMode {
    /// Four complementary stems: vocals, music, drums, residual.
    FourStem,
    /// Five stems: vocals, instrumental (= 1 - vocals), drums, bass, other.
    FiveStem,
}

impl StemMode {
    /// Resolve a stem mode from its option string.
    pub fn from_option(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "four_stem" | "four" | "4" => Ok(Self::FourStem),
            "five_stem" | "five" | "5" => Ok(Self::FiveStem),
            other => Err(format!(
                "Unsupported stem_mode {other:?}; supported modes: {}",
                STEM_MODE_CHOICES.join(", ")
            )),
        }
    }

    /// Canonical option string for this stem mode.
    pub fn name(self) -> &'static str {
        match self {
            Self::FourStem => "four_stem",
            Self::FiveStem => "five_stem",
        }
    }

    /// All stems belonging to this mode in canonical status order.
    pub fn stems(self) -> &'static [Stem] {
        match self {
            Self::FourStem => &Stem::FOUR_STEM_ALL,
            Self::FiveStem => &Stem::FIVE_STEM_ALL,
        }
    }

    /// Full partition covers whose gains sum to one at every time-frequency bin.
    pub fn partition_covers(self) -> &'static [&'static [Stem]] {
        match self {
            Self::FourStem => &[&[Stem::Vocals, Stem::Music, Stem::Drums, Stem::Residual]],
            Self::FiveStem => &[
                &[Stem::Vocals, Stem::Instrumental],
                &[Stem::Vocals, Stem::Drums, Stem::Bass, Stem::Other],
            ],
        }
    }
}

/// One of the stems a separation produces across four-stem and five-stem modes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Stem {
    Vocals,
    Music,
    Drums,
    Residual,
    Instrumental,
    Bass,
    Other,
}

impl Stem {
    /// Resolve a stem name within a specific [`StemMode`].
    pub fn from_name_for_mode(name: &str, mode: StemMode) -> R<Self> {
        let lower = name.trim().to_ascii_lowercase();
        match mode {
            StemMode::FourStem => match lower.as_str() {
                "vocal" | "vocals" | "voice" | "voices" | "dialogue" | "dialog" => Ok(Self::Vocals),
                "music" | "harmonic" | "harmonics" | "instrumental" => Ok(Self::Music),
                "drum" | "drums" | "percussion" | "percussive" => Ok(Self::Drums),
                "residual" | "sfx" | "effects" | "leftover" => Ok(Self::Residual),
                "bass" | "other" | "karaoke" => Err(format!(
                    "Unsupported stem {name:?} in four_stem mode; supported stems: {} (set stem_mode=\"five_stem\" for {})",
                    FOUR_STEM_CHOICES.join(", "),
                    FIVE_STEM_CHOICES.join(", ")
                )),
                _ => Err(format!(
                    "Unsupported stem {name:?}; supported stems: {}",
                    FOUR_STEM_CHOICES.join(", ")
                )),
            },
            StemMode::FiveStem => match lower.as_str() {
                "vocal" | "vocals" | "voice" | "voices" | "dialogue" | "dialog" => Ok(Self::Vocals),
                "instrumental" | "karaoke" => Ok(Self::Instrumental),
                "drum" | "drums" | "percussion" | "percussive" => Ok(Self::Drums),
                "bass" => Ok(Self::Bass),
                "other" => Ok(Self::Other),
                "music" | "harmonic" | "harmonics" | "residual" | "sfx" | "effects" | "leftover" => Err(format!(
                    "Unsupported stem {name:?} in five_stem mode; supported stems: {} (set stem_mode=\"four_stem\" for {})",
                    FIVE_STEM_CHOICES.join(", "),
                    FOUR_STEM_CHOICES.join(", ")
                )),
                _ => Err(format!(
                    "Unsupported stem {name:?}; supported stems: {}",
                    FIVE_STEM_CHOICES.join(", ")
                )),
            },
        }
    }

    /// Resolve a stem from its name in the default four-stem mode.
    pub fn from_name(name: &str) -> R<Self> {
        Self::from_name_for_mode(name, StemMode::FourStem)
    }

    /// The name this stem reports in results and status output.
    pub fn name(self) -> &'static str {
        match self {
            Self::Vocals => "vocals",
            Self::Music => "music",
            Self::Drums => "drums",
            Self::Residual => "residual",
            Self::Instrumental => "instrumental",
            Self::Bass => "bass",
            Self::Other => "other",
        }
    }

    /// Every four-stem mode stem, in status order.
    pub const FOUR_STEM_ALL: [Self; 4] = [Self::Vocals, Self::Music, Self::Drums, Self::Residual];

    /// Every five-stem mode stem, in status order.
    pub const FIVE_STEM_ALL: [Self; 5] = [
        Self::Vocals,
        Self::Instrumental,
        Self::Drums,
        Self::Bass,
        Self::Other,
    ];

    /// Backward-compatible alias for the default four-stem layout.
    pub const ALL: [Self; 4] = Self::FOUR_STEM_ALL;
}

/// The separation settings one run uses, already validated.
#[derive(Debug, Clone)]
pub struct SeparationPolicy {
    /// Four-stem or five-stem separation layout.
    pub stem_mode: StemMode,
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
    /// takes in four-stem mode.
    pub residual_share: f64,
    /// Lower frequency edge (Hz) of the bass crossover in five-stem mode.
    pub bass_band_low_hz: f64,
    /// Upper frequency edge (Hz) of the bass crossover in five-stem mode.
    pub bass_band_high_hz: f64,
    /// Whether autocorrelation-based repeating-background separation is enabled.
    pub repetition_separation: bool,
    /// Maximum autocorrelation lag in STFT frames for repetition analysis.
    pub repetition_max_lag: usize,
    /// Weight in `[0, 1]` controlling how strongly repeating background
    /// periodicity modulates the percussive/drum claim.
    pub repetition_weight: f64,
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

/// Truthful written-signal level summary for one stem.
#[derive(Debug, Clone)]
pub struct StemLevelSummary {
    pub stem: Stem,
    /// Peak absolute amplitude of the written (clamped to `[-1, 1]`) signal.
    pub peak: f64,
    /// Root mean square of the written (clamped to `[-1, 1]`) signal.
    pub rms: f64,
    /// Peak absolute amplitude of the pre-clamp rendered signal.
    pub unclipped_peak: f64,
    /// Whether any rendered sample exceeded `[-1, 1]` or was non-finite.
    pub clipped: bool,
    /// Exact count of samples clamped to `[-1, 1]` on output.
    pub clipped_samples: u64,
}

/// Informational whole-signal reconstruction measurement for one full stem cover.
#[derive(Debug, Clone)]
pub struct ReconstructionCover {
    /// Stem keys summed in this cover.
    pub stems: Vec<&'static str>,
    /// Whole-signal peak absolute sample difference against the source mixture.
    pub max_abs_error: f64,
    /// Whole-signal relative RMS error against the source mixture.
    pub relative_rms_error: f64,
    /// Informational indicator: `max_abs_error <= RECONSTRUCTION_TOLERANCE`.
    pub within_tolerance: bool,
}

/// One separation: the spectra of every channel, the four evidence maps, and
/// the repeating-background periodicity profile.
pub struct Separation {
    policy: SeparationPolicy,
    sample_rate: u32,
    channels: usize,
    source_frames: usize,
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
    /// Dominant repetition period in STFT frames (0 when disabled or undetected).
    repetition_period_frames: usize,
    /// Per-bin repeating-background self-similarity in `[0, 1]`.
    repetition_profile: Vec<f32>,
    /// Mean repeating-background similarity across frequency bins.
    repetition_mean_similarity: f64,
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
        let (repetition_period_frames, repetition_profile) = if policy.repetition_separation {
            let min_lag = ceil_div(fft_size, spectra[0].hop_size.max(1)).max(1);
            repetition_analysis(&mid, frames, bins, min_lag, policy.repetition_max_lag, workers)
        } else {
            (0, vec![0.0f32; bins])
        };
        let repetition_mean_similarity = if bins == 0 {
            0.0
        } else {
            repetition_profile
                .iter()
                .map(|&v| f64::from(v))
                .sum::<f64>()
                / (bins as f64)
        };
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
            source_frames: frames_per_channel,
            frames,
            bins,
            spectra,
            harmonic,
            percussive,
            voice,
            flatness,
            repetition_period_frames,
            repetition_profile,
            repetition_mean_similarity,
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

    /// Number of real source frames analysed, before padding.
    pub fn source_frames(&self) -> usize {
        self.source_frames
    }

    /// How many frames the analysis produced.
    pub fn frames(&self) -> usize {
        self.frames
    }

    /// How many positive-frequency bins one frame carries.
    pub fn bins(&self) -> usize {
        self.bins
    }

    /// Dominant repetition period in STFT frames (0 when disabled or undetected).
    pub fn repetition_period_frames(&self) -> usize {
        self.repetition_period_frames
    }

    /// Dominant repetition period in seconds (0.0 when disabled or undetected).
    pub fn repetition_period_seconds(&self) -> f64 {
        if self.repetition_period_frames == 0 || self.spectra.is_empty() {
            return 0.0;
        }
        let samples = self.repetition_period_frames as f64 * self.spectra[0].hop_size as f64;
        samples / self.sample_rate.max(1) as f64
    }

    /// Mean per-bin repeating-background self-similarity across bins.
    pub fn repetition_mean_similarity(&self) -> f64 {
        self.repetition_mean_similarity
    }

    /// The length one padded stem renders to before trimming to the source.
    pub fn synthesis_length(&self) -> usize {
        (self.frames.saturating_sub(1)) * self.spectra[0].hop_size + self.spectra[0].fft_size
    }

    /// Per-bin repeating-background gain multiplier for `bin`.
    #[inline]
    fn repetition_scale(&self, bin: usize) -> f64 {
        if self.policy.repetition_separation && self.repetition_period_frames > 0 {
            let w = self.policy.repetition_weight.clamp(0.0, 1.0);
            let rep = f64::from(self.repetition_profile[bin]).clamp(0.0, 1.0);
            (1.0 - 0.5 * w) + w * rep
        } else {
            1.0
        }
    }

    /// The gain one stem gives one bin.
    ///
    /// Every full partition of the active [`StemMode`] sums to one at every
    /// `(frame, bin)`, so re-adding the partition returns the input sample for
    /// sample up to rounding.
    pub fn gain(&self, stem: Stem, frame: usize, bin: usize) -> f64 {
        let row = frame * self.bins + bin;
        stem_gain_for_policy(
            stem,
            &self.policy,
            bin,
            self.sample_rate,
            f64::from(self.harmonic[row]),
            f64::from(self.percussive[row]),
            f64::from(self.voice[row]),
            f64::from(self.flatness[row]),
            self.repetition_scale(bin),
        )
    }

    /// Render one stem of every channel, interleaved, trimmed to `[0..limit_frames)`
    /// of the source signal (removing the leading/trailing analysis padding)
    /// using bounded chunked synthesis.
    pub fn render_trimmed(&self, stem: Stem, limit_frames: usize, workers: usize) -> Vec<f32> {
        let mut out = vec![0.0f32; limit_frames.saturating_mul(self.channels)];
        if limit_frames == 0 || self.channels == 0 || self.spectra.is_empty() {
            return out;
        }
        let pad = self.spectra[0].pad;
        let hop = self.spectra[0].hop_size.max(1);
        let target_start = pad;
        let target_end = pad.saturating_add(limit_frames);
        let chunk_frames = workers.max(1).saturating_mul(32);
        let first_wave = pad / hop;
        for (channel_idx, spectrum) in self.spectra.iter().enumerate() {
            let mut wave_start = first_wave;
            while wave_start < self.frames {
                if wave_start * hop >= target_end {
                    break;
                }
                let wave_end = (wave_start + chunk_frames).min(self.frames);
                spectrum.resynth_wave(
                    |frame, bin| self.gain(stem, frame, bin),
                    wave_start,
                    wave_end,
                    workers,
                    |out_start, local| {
                        let seg_start = out_start.max(target_start);
                        let seg_end = out_start.saturating_add(local.len()).min(target_end);
                        if seg_start >= seg_end {
                            return;
                        }
                        for p in seg_start..seg_end {
                            let real_idx = p - target_start;
                            out[real_idx * self.channels + channel_idx] =
                                local[p - out_start] as f32;
                        }
                    },
                );
                wave_start = wave_end;
            }
        }
        out
    }

    /// Stream one stem of every channel, interleaved, trimmed to `[0..limit_frames)`
    /// of the source signal (removing the leading/trailing analysis padding)
    /// into `sink` in bounded waves so neither a full-length interleaved PCM
    /// buffer nor a full-length container buffer is ever allocated in memory.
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
        let pad = self.spectra[0].pad;
        let hop = self.spectra[0].hop_size.max(1);
        let total = self.synthesis_length();
        let target_start = pad;
        let target_end = pad.saturating_add(limit_frames);
        let chunk_frames = workers.max(1).saturating_mul(32);
        let mut wave_interleaved: Vec<f32> = Vec::new();
        let mut wave_start = pad / hop;
        while wave_start < self.frames {
            let wave_out_start = wave_start * hop;
            if wave_out_start >= target_end {
                break;
            }
            let wave_end = (wave_start + chunk_frames).min(self.frames);
            let wave_out_end = if wave_end == self.frames {
                total
            } else {
                wave_end * hop
            };
            let seg_start = wave_out_start.max(target_start);
            let seg_end = wave_out_end.min(target_end);
            if seg_start < seg_end {
                let wave_len = seg_end - seg_start;
                wave_interleaved.clear();
                wave_interleaved.resize(wave_len.saturating_mul(self.channels), 0.0f32);
                for (channel_idx, spectrum) in self.spectra.iter().enumerate() {
                    spectrum.resynth_wave(
                        |frame, bin| self.gain(stem, frame, bin),
                        wave_start,
                        wave_end,
                        workers,
                        |out_start, local| {
                            let lo = out_start.max(seg_start);
                            let hi = out_start.saturating_add(local.len()).min(seg_end);
                            if lo >= hi {
                                return;
                            }
                            for p in lo..hi {
                                let rel = p - seg_start;
                                wave_interleaved[rel * self.channels + channel_idx] =
                                    local[p - out_start] as f32;
                            }
                        },
                    );
                }
                sink(&wave_interleaved)?;
            }
            wave_start = wave_end;
        }
        Ok(())
    }

    /// Render one stem of every channel, interleaved, trimmed to `source_frames`.
    pub fn render(&self, stem: Stem, workers: usize) -> Vec<f32> {
        self.render_trimmed(stem, self.source_frames, workers)
    }

    /// Measure truthful written-signal levels for `stems` and informational
    /// whole-signal reconstruction accuracy for every full partition cover
    /// contained in `stems`, streaming wave-by-wave over `[0..source_frames)`
    /// without materialising any full-length stem buffer.
    ///
    /// Both `analyze` and `separate` evaluate the exact same trimmed
    /// `[0..source_frames)` samples clamped to `[-1, 1]`, so their per-stem
    /// peak, RMS, clipping counts, and reconstruction metrics agree identically.
    pub fn measure_stems_and_reconstruction(
        &self,
        source_interleaved: &[f32],
        stems: &[Stem],
        workers: usize,
    ) -> (Vec<StemLevelSummary>, Vec<ReconstructionCover>) {
        let total_samples = self.source_frames.saturating_mul(self.channels);
        let mut peaks = vec![0.0f64; stems.len()];
        let mut sum_sqs = vec![0.0f64; stems.len()];
        let mut unclipped_peaks = vec![0.0f64; stems.len()];
        let mut clipped_counts = vec![0u64; stems.len()];

        // Identify full partition covers contained in `stems`.
        let active_covers: Vec<(&'static [Stem], Vec<usize>)> = self
            .policy
            .stem_mode
            .partition_covers()
            .iter()
            .filter_map(|&cover| {
                let mut indices = Vec::with_capacity(cover.len());
                for &required in cover {
                    let pos = stems.iter().position(|&s| s == required)?;
                    indices.push(pos);
                }
                Some((cover, indices))
            })
            .collect();

        let mut cover_max_err = vec![0.0f64; active_covers.len()];
        let mut cover_sum_err_sq = vec![0.0f64; active_covers.len()];
        let mut sum_src_sq = 0.0f64;

        if self.source_frames > 0 && self.channels > 0 && !self.spectra.is_empty() {
            let pad = self.spectra[0].pad;
            let hop = self.spectra[0].hop_size.max(1);
            let total = self.synthesis_length();
            let target_start = pad;
            let target_end = pad.saturating_add(self.source_frames);
            let chunk_frames = workers.max(1).saturating_mul(32);

            let mut stem_wave: Vec<f32> = Vec::new();
            let mut cover_sums: Vec<Vec<f64>> = vec![Vec::new(); active_covers.len()];
            let mut wave_start = pad / hop;
            while wave_start < self.frames {
                let wave_out_start = wave_start * hop;
                if wave_out_start >= target_end {
                    break;
                }
                let wave_end = (wave_start + chunk_frames).min(self.frames);
                let wave_out_end = if wave_end == self.frames {
                    total
                } else {
                    wave_end * hop
                };
                let seg_start = wave_out_start.max(target_start);
                let seg_end = wave_out_end.min(target_end);
                if seg_start < seg_end {
                    let wave_frames = seg_end - seg_start;
                    let wave_samples = wave_frames.saturating_mul(self.channels);
                    let real_sample_start = (seg_start - target_start).saturating_mul(self.channels);

                    for buf in &mut cover_sums {
                        buf.clear();
                        buf.resize(wave_samples, 0.0f64);
                    }

                    for (stem_idx, &stem) in stems.iter().enumerate() {
                        stem_wave.clear();
                        stem_wave.resize(wave_samples, 0.0f32);
                        for (channel_idx, spectrum) in self.spectra.iter().enumerate() {
                            spectrum.resynth_wave(
                                |frame, bin| self.gain(stem, frame, bin),
                                wave_start,
                                wave_end,
                                workers,
                                |out_start, local| {
                                    let lo = out_start.max(seg_start);
                                    let hi = out_start.saturating_add(local.len()).min(seg_end);
                                    if lo >= hi {
                                        return;
                                    }
                                    for p in lo..hi {
                                        let rel = p - seg_start;
                                        stem_wave[rel * self.channels + channel_idx] =
                                            local[p - out_start] as f32;
                                    }
                                },
                            );
                        }

                        for (i, &raw_f32) in stem_wave.iter().enumerate() {
                            let raw = f64::from(raw_f32);
                            let raw_abs = raw.abs();
                            if raw_abs.is_finite() && raw_abs > unclipped_peaks[stem_idx] {
                                unclipped_peaks[stem_idx] = raw_abs;
                            }
                            let written = if raw.is_finite() {
                                if raw_abs > 1.0 {
                                    clipped_counts[stem_idx] += 1;
                                }
                                raw.clamp(-1.0, 1.0)
                            } else {
                                clipped_counts[stem_idx] += 1;
                                0.0
                            };
                            let w_abs = written.abs();
                            if w_abs > peaks[stem_idx] {
                                peaks[stem_idx] = w_abs;
                            }
                            sum_sqs[stem_idx] += written * written;
                            for (cover_idx, (_, indices)) in active_covers.iter().enumerate() {
                                if indices.contains(&stem_idx) {
                                    cover_sums[cover_idx][i] += written;
                                }
                            }
                        }
                    }

                    let src_slice = &source_interleaved
                        [real_sample_start..(real_sample_start + wave_samples).min(source_interleaved.len())];
                    for (i, &src_sample) in src_slice.iter().enumerate() {
                        let s = f64::from(src_sample);
                        sum_src_sq += s * s;
                        for (cover_idx, sum_buf) in cover_sums.iter().enumerate() {
                            let diff = sum_buf[i] - s;
                            let err = diff.abs();
                            if err > cover_max_err[cover_idx] {
                                cover_max_err[cover_idx] = err;
                            }
                            cover_sum_err_sq[cover_idx] += diff * diff;
                        }
                    }
                }
                wave_start = wave_end;
            }
        }

        let denom = total_samples.max(1) as f64;
        let levels = stems
            .iter()
            .enumerate()
            .map(|(idx, &stem)| StemLevelSummary {
                stem,
                peak: peaks[idx],
                rms: (sum_sqs[idx] / denom).sqrt(),
                unclipped_peak: unclipped_peaks[idx],
                clipped: clipped_counts[idx] > 0,
                clipped_samples: clipped_counts[idx],
            })
            .collect();

        let covers = active_covers
            .iter()
            .enumerate()
            .map(|(idx, (cover, _))| {
                let max_abs_error = cover_max_err[idx];
                let relative_rms_error = if sum_src_sq > 0.0 {
                    (cover_sum_err_sq[idx] / sum_src_sq).sqrt()
                } else {
                    0.0
                };
                ReconstructionCover {
                    stems: cover.iter().map(|s| s.name()).collect(),
                    max_abs_error,
                    relative_rms_error,
                    within_tolerance: max_abs_error <= RECONSTRUCTION_TOLERANCE,
                }
            })
            .collect();

        (levels, covers)
    }

    /// The measured configuration of this separation, for a status report.
    pub fn report(&self) -> Value {
        let mut policy = Map::new();
        policy.insert("stem_mode".into(), json!(self.policy.stem_mode.name()));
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
        policy.insert("bass_band_low_hz".into(), json!(self.policy.bass_band_low_hz));
        policy.insert("bass_band_high_hz".into(), json!(self.policy.bass_band_high_hz));
        policy.insert(
            "repetition_separation".into(),
            json!(self.policy.repetition_separation),
        );
        policy.insert(
            "repetition_max_lag".into(),
            json!(self.policy.repetition_max_lag),
        );
        policy.insert(
            "repetition_weight".into(),
            json!(self.policy.repetition_weight),
        );
        let mut state = Map::new();
        state.insert("channels".into(), json!(self.channels));
        state.insert("source_frames".into(), json!(self.source_frames));
        state.insert("frames".into(), json!(self.frames));
        state.insert("bins".into(), json!(self.bins));
        state.insert("sample_rate".into(), json!(self.sample_rate));
        state.insert("synthesis_length".into(), json!(self.synthesis_length()));
        state.insert(
            "repetition_period_frames".into(),
            json!(self.repetition_period_frames),
        );
        json!({ "policy": policy, "state": state })
    }
}

/// Linear ramp from zero at `low` to one at `high`, clamped at both ends.
pub fn linear_ramp(value: f64, low: f64, high: f64) -> f64 {
    if high <= low {
        return if value >= high { 1.0 } else { 0.0 };
    }
    ((value - low) / (high - low)).clamp(0.0, 1.0)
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

/// The gain one stem gives one bin under `policy`, preserving the exact
/// partition-to-one invariant in both four-stem and five-stem modes.
pub fn stem_gain_for_policy(
    stem: Stem,
    policy: &SeparationPolicy,
    bin: usize,
    sample_rate: u32,
    harmonic: f64,
    percussive: f64,
    voice: f64,
    flatness: f64,
    repetition_scale: f64,
) -> f64 {
    let base_drum = sharpen(
        percussive / (percussive + harmonic + MAGNITUDE_FLOOR),
        policy.mask_strength,
    );
    let drum_share = (base_drum * repetition_scale).clamp(0.0, 1.0);
    let harmonic_share = 1.0 - drum_share;
    let voice_share = voice.clamp(0.0, 1.0);
    let residual_evidence = flatness.clamp(0.0, 1.0);

    match policy.stem_mode {
        StemMode::FourStem => match stem {
            Stem::Drums => drum_share,
            Stem::Vocals => harmonic_share * voice_share,
            Stem::Music => {
                harmonic_share
                    * (1.0 - voice_share)
                    * (1.0 - policy.residual_share * residual_evidence)
            }
            Stem::Residual => {
                harmonic_share * (1.0 - voice_share) * policy.residual_share * residual_evidence
            }
            Stem::Instrumental => 1.0 - harmonic_share * voice_share,
            Stem::Bass | Stem::Other => 0.0,
        },
        StemMode::FiveStem => {
            let bin_hz = (sample_rate as f64 / policy.fft_size.max(1) as f64) * (bin as f64);
            let bass_weight =
                1.0 - linear_ramp(bin_hz, policy.bass_band_low_hz, policy.bass_band_high_hz);
            // Keep sub-bass fundamentals out of vocals in five-stem mode so low
            // centre-panned bass instruments land cleanly in the bass stem.
            let vocal_bass_guard = linear_ramp(
                bin_hz,
                policy.bass_band_low_hz * 0.5,
                policy.bass_band_low_hz * (4.0 / 3.0),
            );
            let vocal_mask = (harmonic_share * voice_share * vocal_bass_guard).clamp(0.0, 1.0);
            let non_vocal_harmonic = (harmonic_share - vocal_mask).max(0.0);
            match stem {
                Stem::Vocals => vocal_mask,
                Stem::Instrumental => 1.0 - vocal_mask,
                Stem::Drums => drum_share,
                Stem::Bass => non_vocal_harmonic * bass_weight,
                Stem::Other => non_vocal_harmonic * (1.0 - bass_weight),
                Stem::Music | Stem::Residual => 0.0,
            }
        }
    }
}

/// The gain one stem gives one bin in four-stem mode, from the four
/// measurements of it.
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
        Stem::Instrumental => 1.0 - harmonic_share * voice_share,
        Stem::Bass | Stem::Other => 0.0,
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
#[allow(clippy::too_many_arguments)]
pub fn validate_policy(
    stem_mode: StemMode,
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
    bass_band_low_hz: f64,
    bass_band_high_hz: f64,
    repetition_separation: bool,
    repetition_max_lag: usize,
    repetition_weight: f64,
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
    if !kaiser_beta.is_finite() || kaiser_beta < 0.0 {
        return Err(format!(
            "audio_stem_separation: kaiser_beta must be a finite value of at least 0, got {kaiser_beta}"
        ));
    }
    if !mask_strength.is_finite() || mask_strength <= 0.0 {
        return Err(format!(
            "audio_stem_separation: mask_strength must be a finite value above zero, got {mask_strength}"
        ));
    }
    if hpss_time_width < 1 || hpss_time_width % 2 == 0 {
        return Err(format!(
            "audio_stem_separation: hpss_time_width must be an odd positive count, got {hpss_time_width}"
        ));
    }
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
    if !bass_band_low_hz.is_finite() || bass_band_low_hz < 0.0 {
        return Err(format!(
            "audio_stem_separation: bass_band_low_hz must be at least zero, got {bass_band_low_hz}"
        ));
    }
    if !bass_band_high_hz.is_finite() || bass_band_high_hz <= bass_band_low_hz {
        return Err(format!(
            "audio_stem_separation: bass_band_high_hz must be above bass_band_low_hz of {bass_band_low_hz}, got {bass_band_high_hz}"
        ));
    }
    if sample_rate > 0 {
        let rate = sample_rate as f64;
        if voice_band_high_hz > rate {
            return Err(format!(
                "audio_stem_separation: voice_band_high_hz of {voice_band_high_hz} is above the {rate} Hz sample rate of the input"
            ));
        }
        if bass_band_high_hz > rate {
            return Err(format!(
                "audio_stem_separation: bass_band_high_hz of {bass_band_high_hz} is above the {rate} Hz sample rate of the input"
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
    if !residual_share.is_finite() || !(0.0..=1.0).contains(&residual_share) {
        return Err(format!(
            "audio_stem_separation: residual_share must be between zero and one, got {residual_share}"
        ));
    }
    if repetition_max_lag < 1 {
        return Err(format!(
            "audio_stem_separation: repetition_max_lag must be at least 1, got {repetition_max_lag}"
        ));
    }
    if !repetition_weight.is_finite() || !(0.0..=1.0).contains(&repetition_weight) {
        return Err(format!(
            "audio_stem_separation: repetition_weight must be between zero and one, got {repetition_weight}"
        ));
    }
    Ok(SeparationPolicy {
        stem_mode,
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
        bass_band_low_hz,
        bass_band_high_hz,
        repetition_separation,
        repetition_max_lag,
        repetition_weight,
    })
}

/// Streaming source of interleaved `f32` audio frames in `[-1.0, 1.0]`.
pub trait PcmFrameSource {
    /// Sample rate in Hz.
    fn sample_rate(&self) -> u32;
    /// Channel count (`>= 1`).
    fn channels(&self) -> usize;
    /// Exact total number of per-channel audio frames in the source.
    fn total_frames(&self) -> usize;
    /// Append up to `max_frames` interleaved `f32` frames to `dst` and return
    /// the number of frames appended (0 only at EOF).
    fn read_frames(&mut self, max_frames: usize, dst: &mut Vec<f32>) -> R<usize>;
    /// Rewind back to frame 0 for a second streaming pass.
    fn rewind(&mut self) -> R<()>;
}

/// Slice-backed [`PcmFrameSource`] over an already-decoded interleaved buffer.
pub struct SliceFrameSource<'a> {
    samples: &'a [f32],
    sample_rate: u32,
    channels: usize,
    total_frames: usize,
    cursor_frames: usize,
}

impl<'a> SliceFrameSource<'a> {
    /// Build a slice frame source validating frame alignment.
    pub fn new(samples: &'a [f32], channels: usize, sample_rate: u32) -> R<Self> {
        let channels = channels.max(1);
        if samples.len() % channels != 0 {
            return Err(format!(
                "audio_stem_separation: {} samples are not a whole number of {}-channel frames",
                samples.len(),
                channels
            ));
        }
        let total_frames = samples.len() / channels;
        if total_frames == 0 {
            return Err("audio_stem_separation: the input carries no audio frames".to_owned());
        }
        Ok(Self {
            samples,
            sample_rate,
            channels,
            total_frames,
            cursor_frames: 0,
        })
    }
}

impl PcmFrameSource for SliceFrameSource<'_> {
    fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn channels(&self) -> usize {
        self.channels
    }

    fn total_frames(&self) -> usize {
        self.total_frames
    }

    fn read_frames(&mut self, max_frames: usize, dst: &mut Vec<f32>) -> R<usize> {
        let remaining = self.total_frames.saturating_sub(self.cursor_frames);
        let take = max_frames.min(remaining);
        if take == 0 {
            return Ok(0);
        }
        let lo = self.cursor_frames.saturating_mul(self.channels);
        let hi = lo.saturating_add(take.saturating_mul(self.channels));
        dst.extend_from_slice(&self.samples[lo..hi]);
        self.cursor_frames += take;
        Ok(take)
    }

    fn rewind(&mut self) -> R<()> {
        self.cursor_frames = 0;
        Ok(())
    }
}

/// Summary of streaming repetition-based background analysis.
#[derive(Debug, Clone)]
pub struct StreamingRepetitionSummary {
    /// Dominant repetition period in STFT frames (0 when disabled or undetected).
    pub period_frames: usize,
    /// Dominant repetition period in seconds (0.0 when disabled or undetected).
    pub period_seconds: f64,
    /// Mean repeating-background similarity across bins in `[0, 1]`.
    pub mean_similarity: f64,
    /// Per-bin repeating-background self-similarity in `[0, 1]`.
    pub profile: Vec<f32>,
}

/// Structural summary produced by [`stream_separate`].
#[derive(Debug, Clone)]
pub struct StreamingSeparationReport {
    /// Total padded STFT frames analysed.
    pub frames_analysed: usize,
    /// Positive-frequency bins per STFT frame.
    pub bins: usize,
    /// Bounded STFT frame window processed per streaming chunk.
    pub window_frames: usize,
    /// Repetition analysis summary.
    pub repetition: StreamingRepetitionSummary,
}

/// Choose a bounded STFT frame window for streaming processing.
///
/// When `stream_block_samples > 0`, the window matches the caller-requested
/// block size in STFT hops; otherwise it targets a ~10 MiB active chunk
/// working set (64 STFT frames for default 4096-point stereo audio), keeping
/// the separator's STFT working-set memory constant with respect to track
/// duration while giving multicore workers plenty of independent frames per
/// chunk. Total process memory stays constant only when the caller pairs this
/// with a disk-streaming [`PcmFrameSource`] (such as RIFF WAVE); inputs that
/// decode into an in-memory PCM buffer still retain that buffer separately.
pub fn choose_stream_window_frames(
    total_stft_frames: usize,
    channels: usize,
    policy: &SeparationPolicy,
    workers: usize,
    stream_block_samples: usize,
) -> usize {
    let total = total_stft_frames.max(1);
    let ch = channels.max(1);
    if stream_block_samples > 0 {
        let block_frames = (stream_block_samples / ch).max(1);
        return ceil_div(block_frames, policy.hop_size.max(1))
            .max(1)
            .min(total);
    }
    let bins = (policy.fft_size / 2 + 1).max(1);
    // Per active frame: complex spectra per channel (16 B/bin) + mid (8 B/bin)
    // + 4 f64 evidence planes (32 B/bin).
    let per_frame_bytes = ch
        .saturating_mul(bins)
        .saturating_mul(16)
        .saturating_add(bins.saturating_mul(40))
        .max(1);
    let target_bytes: usize = 10 * 1024 * 1024;
    let floor_frames = workers.clamp(1, 16);
    let auto_frames = (target_bytes / per_frame_bytes).clamp(floor_frames, 64);
    auto_frames.min(total).max(1)
}

/// Peak resident working-set bytes held by [`stream_separate`] for a bounded
/// streaming window of `window_frames` STFT frames.
///
/// Independent of total track duration once `total_stft_frames >= window_frames`.
/// Covers only the separator's STFT/overlap-add working set and excludes any
/// full-track PCM buffer retained by a decoded non-WAVE [`PcmFrameSource`].
#[allow(clippy::too_many_arguments)]
pub fn estimate_streaming_working_bytes(
    source_frames: usize,
    channels: usize,
    policy: &SeparationPolicy,
    stems_count: usize,
    covers_count: usize,
    workers: usize,
    window_frames: usize,
) -> u64 {
    let ch = channels.max(1) as u64;
    let n = policy.fft_size.max(2);
    let hop = policy.hop_size.max(1);
    let bins = (n / 2 + 1) as u64;
    let total_stft = padded_stft_frames(source_frames.max(1), n, hop);
    let win = window_frames.clamp(1, total_stft.max(1)) as u64;
    let half_t = (policy.hpss_time_width / 2) as u64;
    let stems_u64 = stems_count.max(1) as u64;

    let held_spec = win.saturating_add(half_t).min(total_stft as u64);
    let held_mid = win
        .saturating_add(half_t.saturating_mul(2))
        .min(total_stft as u64);
    let spec_ring = held_spec
        .saturating_mul(ch)
        .saturating_mul(bins)
        .saturating_mul(16);
    let mid_ring = held_mid.saturating_mul(bins).saturating_mul(8);
    // Chunk evidence: harmonic, percussive, flatness, voice (f64).
    let evidence = win.saturating_mul(bins).saturating_mul(32);
    // Overlap-add carry + energy buffers per (stem, channel).
    let tail_len = n.saturating_sub(hop) as u64;
    let carry = stems_u64
        .saturating_mul(ch)
        .saturating_mul(tail_len)
        .saturating_mul(16);
    // Sliding real PCM buffer covering lookahead + chunk + FFT frame.
    let pcm_frames = win
        .saturating_add(half_t)
        .saturating_mul(hop as u64)
        .saturating_add(n as u64)
        .min(source_frames.max(1) as u64);
    let pcm_buf = pcm_frames.saturating_mul(ch).saturating_mul(4);

    // Parallel FFT / median / synthesis scratch.
    let fft_scratch = fft_worker_scratch_bytes(n);
    let workers_u64 = workers.clamp(1, held_spec.max(1) as usize) as u64;
    let chunk_out_len = win
        .saturating_sub(1)
        .saturating_mul(hop as u64)
        .saturating_add(n as u64);
    let synth_workers = workers.clamp(1, win.max(1) as usize) as u64;
    let synth_local = chunk_out_len
        .saturating_add(synth_workers.saturating_mul(n as u64))
        .saturating_mul(16);
    let synth_scratch = chunk_out_len
        .saturating_mul(16)
        .saturating_add(synth_local)
        .saturating_add(synth_workers.saturating_mul(fft_scratch));
    let analysis_scratch = workers_u64.saturating_mul(fft_scratch);
    let time_win = (policy.hpss_time_width.min(held_mid as usize) + 1) as u64;
    let median_scratch = (workers.clamp(1, bins as usize) as u64)
        .saturating_mul(held_mid.saturating_mul(2).saturating_add(time_win))
        .saturating_mul(8);

    // Per-chunk interleaved output slices for each stem + reconstruction sums.
    let chunk_real_frames = win
        .saturating_mul(hop as u64)
        .saturating_add(n as u64)
        .min(source_frames.max(1) as u64);
    let output_chunks = chunk_real_frames
        .saturating_mul(ch)
        .saturating_mul(stems_u64.saturating_mul(4).saturating_add((covers_count as u64).saturating_mul(8)));

    let pass2_bytes = spec_ring
        .saturating_add(mid_ring)
        .saturating_add(evidence)
        .saturating_add(carry)
        .saturating_add(pcm_buf)
        .saturating_add(output_chunks)
        .saturating_add(synth_scratch.max(analysis_scratch).max(median_scratch));

    let pass1_bytes = if policy.repetition_separation {
        let min_lag = ceil_div(n, hop).max(1);
        let rep_bytes = StreamingRepetitionAccumulator::estimated_bytes(
            total_stft,
            bins as usize,
            min_lag,
            policy.repetition_max_lag,
        );
        let pass1_mid = win.saturating_mul(bins).saturating_mul(8);
        let pass1_pcm = win
            .saturating_mul(hop as u64)
            .saturating_add(n as u64)
            .min(source_frames.max(1) as u64)
            .saturating_mul(ch)
            .saturating_mul(4);
        rep_bytes
            .saturating_add(pass1_mid)
            .saturating_add(pass1_pcm)
            .saturating_add(workers_u64.saturating_mul(fft_scratch))
    } else {
        0
    };

    pass1_bytes.max(pass2_bytes)
}

/// One analysed STFT frame across all channels (`channel * bins + bin`).
struct FrameSpectra {
    re: Vec<f64>,
    im: Vec<f64>,
}

/// Windowed audio stem separation with a bounded, duration-independent
/// separator working set.
///
/// Processes any [`PcmFrameSource`] in bounded STFT frame windows while
/// preserving exact leading/trailing padding, sample alignment, sliding median
/// boundaries, stereo centre and spectral flatness evidence, four-stem and
/// five-stem masks, optional streaming repetition analysis, and overlap-add
/// energy normalisation. Total memory is constant with respect to duration
/// when `source` streams from disk (such as RIFF WAVE); decoded in-memory
/// sources (such as compressed containers) still hold their decoded PCM
/// buffer outside this working set.
///
/// `on_chunk` is called in ascending sample order with `(src_chunk, stem_chunks)`:
/// - `src_chunk`: interleaved `f32` source samples for this window
/// - `stem_chunks`: one interleaved `f32` buffer per stem in `stems`, matching
///   `src_chunk.len()` exactly.
/// The concatenation of all `src_chunk` slices equals the entire source signal
/// of `source.total_frames() * source.channels()` samples.
pub fn stream_separate<S, F>(
    source: &mut S,
    policy: &SeparationPolicy,
    stems: &[Stem],
    workers: usize,
    window_frames: usize,
    mut on_chunk: F,
) -> R<StreamingSeparationReport>
where
    S: PcmFrameSource,
    F: FnMut(&[f32], &[Vec<f32>]) -> R<()>,
{
    let channels = source.channels().max(1);
    let sample_rate = source.sample_rate().max(1);
    let source_frames = source.total_frames();
    if source_frames == 0 {
        return Err("audio_stem_separation: the input carries no audio frames".to_owned());
    }

    let n = policy.fft_size;
    let hop = policy.hop_size.max(1);
    let pad = n.saturating_sub(hop);
    let bins = n / 2 + 1;
    let half_bins = n / 2;
    let total_stft_frames = padded_stft_frames(source_frames, n, hop);
    let chunk_frames = window_frames.clamp(1, total_stft_frames.max(1));
    let window = window_samples(policy.window, policy.kaiser_beta, n);
    let window_ref = &window;
    let half_t = policy.hpss_time_width / 2;

    // Optional Pass 1: streaming repetition autocorrelation over `mid`
    // magnitudes only, releasing its tables before Pass 2 begins.
    let (rep_period_frames, rep_profile) = if policy.repetition_separation {
        let min_lag = ceil_div(n, hop).max(1);
        let mut rep_acc = StreamingRepetitionAccumulator::new(
            total_stft_frames,
            bins,
            min_lag,
            policy.repetition_max_lag,
        );
        if rep_acc.is_active() {
            let mut pcm_buf: Vec<f32> = Vec::new();
            let mut pcm_base_frame: usize = 0;
            let mut eof = false;
            let mut f_start = 0usize;
            while f_start < total_stft_frames {
                let f_end = (f_start + chunk_frames).min(total_stft_frames);
                let need_real_end = ((f_end - 1) * hop + n)
                    .saturating_sub(pad)
                    .min(source_frames);
                while !eof && pcm_base_frame + pcm_buf.len() / channels < need_real_end {
                    let want = need_real_end - (pcm_base_frame + pcm_buf.len() / channels);
                    let got = source.read_frames(want, &mut pcm_buf)?;
                    if got == 0 {
                        eof = true;
                    }
                }
                let count = f_end - f_start;
                let pass_workers = workers.clamp(1, count.max(1));
                let block = ceil_div(count, pass_workers).max(1);
                let pcm_ref = &pcm_buf;
                let mut chunk_mid: Vec<Vec<f64>> = (0..count).map(|_| vec![0.0f64; bins]).collect();

                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(pass_workers);
                    let mut rest = &mut chunk_mid[..];
                    let mut local_start = 0usize;
                    while local_start < count {
                        let local_end = (local_start + block).min(count);
                        let (head, tail) = rest.split_at_mut(local_end - local_start);
                        rest = tail;
                        handles.push(scope.spawn(move || {
                            let mut buf_re = vec![0.0f64; n];
                            let mut buf_im = vec![0.0f64; n];
                            let mut sum_re = vec![0.0f64; bins];
                            let mut sum_im = vec![0.0f64; bins];
                            let inv_ch = 1.0 / (channels as f64);
                            for (offset, row) in head.iter_mut().enumerate() {
                                let f = f_start + local_start + offset;
                                let base = f * hop;
                                sum_re.fill(0.0);
                                sum_im.fill(0.0);
                                for c in 0..channels {
                                    for j in 0..n {
                                        let padded_idx = base + j;
                                        buf_re[j] = if padded_idx >= pad
                                            && padded_idx < pad + source_frames
                                        {
                                            let sample = padded_idx - pad;
                                            let rel = sample - pcm_base_frame;
                                            window_ref[j]
                                                * f64::from(pcm_ref[rel * channels + c])
                                        } else {
                                            0.0
                                        };
                                        buf_im[j] = 0.0;
                                    }
                                    transform_in_place(&mut buf_re, &mut buf_im);
                                    for b in 0..bins {
                                        sum_re[b] += buf_re[b];
                                        sum_im[b] += buf_im[b];
                                    }
                                }
                                for b in 0..bins {
                                    row[b] =
                                        (sum_re[b] * sum_re[b] + sum_im[b] * sum_im[b]).sqrt()
                                            * inv_ch;
                                }
                            }
                        }));
                        local_start = local_end;
                    }
                    for handle in handles {
                        let _ = handle.join();
                    }
                });

                rep_acc.push_chunk(&chunk_mid, workers);
                let drop_before = (f_end * hop).saturating_sub(pad).min(source_frames);
                if drop_before > pcm_base_frame {
                    let drop_frames = (drop_before - pcm_base_frame).min(pcm_buf.len() / channels);
                    pcm_buf.drain(..drop_frames * channels);
                    pcm_base_frame += drop_frames;
                }
                f_start = f_end;
            }
            source.rewind()?;
            rep_acc.finish()
        } else {
            (0, vec![0.0f32; bins])
        }
    } else {
        (0, vec![0.0f32; bins])
    };

    let rep_mean_similarity = if bins == 0 {
        0.0
    } else {
        rep_profile.iter().map(|&v| f64::from(v)).sum::<f64>() / (bins as f64)
    };
    let rep_period_seconds = if rep_period_frames == 0 {
        0.0
    } else {
        (rep_period_frames as f64 * hop as f64) / (sample_rate as f64)
    };
    let rep_scales: Vec<f64> = (0..bins)
        .map(|b| {
            if policy.repetition_separation && rep_period_frames > 0 {
                let w = policy.repetition_weight.clamp(0.0, 1.0);
                let rep = f64::from(rep_profile[b]).clamp(0.0, 1.0);
                (1.0 - 0.5 * w) + w * rep
            } else {
                1.0
            }
        })
        .collect();
    let rep_scales_ref = &rep_scales;

    // Pass 2: bounded sliding-window STFT -> HPSS -> evidence -> overlap-add synthesis.
    let mut pcm_buf: Vec<f32> = Vec::new();
    let mut pcm_base_frame: usize = 0;
    let mut eof = false;

    let mut spec_ring: VecDeque<FrameSpectra> = VecDeque::with_capacity(chunk_frames + half_t + 1);
    let mut mid_ring: VecDeque<Vec<f64>> = VecDeque::with_capacity(chunk_frames + 2 * half_t + 1);
    let mut spec_pool: Vec<FrameSpectra> = Vec::new();
    let mut mid_pool: Vec<Vec<f64>> = Vec::new();
    let mut mid_base_frame: usize = 0;
    let mut next_analyze_frame: usize = 0;
    let mut next_real_emit: usize = 0;

    // Overlap-add carry per (stem, channel) of length `tail_len = n - hop`.
    let tail_len = n.saturating_sub(hop);
    let mut carry_re: Vec<Vec<Vec<f64>>> = (0..stems.len())
        .map(|_| (0..channels).map(|_| vec![0.0f64; tail_len]).collect())
        .collect();
    let mut carry_en: Vec<Vec<Vec<f64>>> = (0..stems.len())
        .map(|_| (0..channels).map(|_| vec![0.0f64; tail_len]).collect())
        .collect();

    // Reusable per-chunk evidence, overlap-add accumulation, and stem output buffers.
    let mut harmonic: Vec<f64> = Vec::new();
    let mut percussive: Vec<f64> = Vec::new();
    let mut flatness: Vec<f64> = Vec::new();
    let mut voice: Vec<f64> = Vec::new();
    let mut acc_re: Vec<f64> = Vec::new();
    let mut acc_en: Vec<f64> = Vec::new();
    let mut stem_chunks: Vec<Vec<f32>> = (0..stems.len()).map(|_| Vec::new()).collect();
    let bin_hz = sample_rate as f64 / n as f64;
    let band_weights: Vec<f64> = (0..bins)
        .map(|b| band_weight(b as f64 * bin_hz, policy.voice_band_low_hz, policy.voice_band_high_hz))
        .collect();
    let band_weights_ref = &band_weights;

    let mut emit_start = 0usize;
    while emit_start < total_stft_frames {
        let emit_end = (emit_start + chunk_frames).min(total_stft_frames);
        let count = emit_end - emit_start;
        let mid_need_start = emit_start.saturating_sub(half_t);
        let mid_need_end = (emit_end + half_t).min(total_stft_frames);

        // 1. Analyse any new STFT frames `[next_analyze_frame .. mid_need_end)`.
        if next_analyze_frame < mid_need_end {
            let new_start = next_analyze_frame;
            let new_count = mid_need_end - new_start;
            let need_real_end = ((mid_need_end - 1) * hop + n)
                .saturating_sub(pad)
                .min(source_frames);
            while !eof && pcm_base_frame + pcm_buf.len() / channels < need_real_end {
                let want = need_real_end - (pcm_base_frame + pcm_buf.len() / channels);
                let got = source.read_frames(want, &mut pcm_buf)?;
                if got == 0 {
                    eof = true;
                }
            }

            let mut new_specs: Vec<FrameSpectra> = Vec::with_capacity(new_count);
            let mut new_mids: Vec<Vec<f64>> = Vec::with_capacity(new_count);
            for _ in 0..new_count {
                let spec = spec_pool.pop().unwrap_or_else(|| FrameSpectra {
                    re: vec![0.0f64; channels * bins],
                    im: vec![0.0f64; channels * bins],
                });
                let mid_row = mid_pool.pop().unwrap_or_else(|| vec![0.0f64; bins]);
                new_specs.push(spec);
                new_mids.push(mid_row);
            }

            let stft_workers = workers.clamp(1, new_count.max(1));
            let block = ceil_div(new_count, stft_workers).max(1);
            let pcm_ref = &pcm_buf;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(stft_workers);
                let mut rest_specs = &mut new_specs[..];
                let mut rest_mids = &mut new_mids[..];
                let mut local_start = 0usize;
                while local_start < new_count {
                    let local_end = (local_start + block).min(new_count);
                    let len = local_end - local_start;
                    let (h_specs, t_specs) = rest_specs.split_at_mut(len);
                    let (h_mids, t_mids) = rest_mids.split_at_mut(len);
                    rest_specs = t_specs;
                    rest_mids = t_mids;
                    handles.push(scope.spawn(move || {
                        let mut buf_re = vec![0.0f64; n];
                        let mut buf_im = vec![0.0f64; n];
                        let inv_ch = 1.0 / (channels as f64);
                        for (offset, (spec, mid_row)) in
                            h_specs.iter_mut().zip(h_mids.iter_mut()).enumerate()
                        {
                            let f = new_start + local_start + offset;
                            let base = f * hop;
                            for c in 0..channels {
                                for j in 0..n {
                                    let padded_idx = base + j;
                                    buf_re[j] = if padded_idx >= pad
                                        && padded_idx < pad + source_frames
                                    {
                                        let sample = padded_idx - pad;
                                        let rel = sample - pcm_base_frame;
                                        window_ref[j] * f64::from(pcm_ref[rel * channels + c])
                                    } else {
                                        0.0
                                    };
                                    buf_im[j] = 0.0;
                                }
                                transform_in_place(&mut buf_re, &mut buf_im);
                                let dst = c * bins;
                                spec.re[dst..dst + bins].copy_from_slice(&buf_re[..bins]);
                                spec.im[dst..dst + bins].copy_from_slice(&buf_im[..bins]);
                            }
                            for b in 0..bins {
                                let mut sre = 0.0;
                                let mut sim = 0.0;
                                for c in 0..channels {
                                    let idx = c * bins + b;
                                    sre += spec.re[idx];
                                    sim += spec.im[idx];
                                }
                                mid_row[b] = (sre * sre + sim * sim).sqrt() * inv_ch;
                            }
                        }
                    }));
                    local_start = local_end;
                }
                for handle in handles {
                    let _ = handle.join();
                }
            });

            for (spec, mid_row) in new_specs.into_iter().zip(new_mids.into_iter()) {
                spec_ring.push_back(spec);
                mid_ring.push_back(mid_row);
            }
            next_analyze_frame = mid_need_end;
        }

        // Drop any old `mid_ring` frames strictly before `mid_need_start`.
        while mid_base_frame < mid_need_start {
            if let Some(old_mid) = mid_ring.pop_front() {
                mid_pool.push(old_mid);
            }
            mid_base_frame += 1;
        }

        // 2. Compute chunk evidence (`harmonic`, `percussive`, `flatness`, `voice`).
        let plane_len = count * bins;
        harmonic.resize(plane_len, 0.0);
        percussive.resize(plane_len, 0.0);
        flatness.resize(plane_len, 0.0);
        voice.resize(plane_len, 0.0);

        let mid_span = mid_need_end - mid_need_start;
        let emit_mid_offset = emit_start - mid_need_start;

        // 2a. Harmonic time median across bins in parallel.
        {
            let h_workers = workers.clamp(1, bins.max(1));
            let block = ceil_div(bins, h_workers).max(1);
            let mid_ring_ref = &mid_ring;
            let time_width = policy.hpss_time_width;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(h_workers);
                let mut b_start = 0usize;
                while b_start < bins {
                    let b_end = (b_start + block).min(bins);
                    handles.push(scope.spawn(move || {
                        let mut col = Vec::with_capacity(mid_span);
                        let mut block_out = Vec::with_capacity((b_end - b_start) * count);
                        for b in b_start..b_end {
                            col.clear();
                            for row_idx in 0..mid_span {
                                col.push(mid_ring_ref[row_idx][b]);
                            }
                            let med = sliding_median(&col, time_width);
                            block_out
                                .extend_from_slice(&med[emit_mid_offset..emit_mid_offset + count]);
                        }
                        (b_start, block_out)
                    }));
                    b_start = b_end;
                }
                for handle in handles {
                    if let Ok((b_start, block_out)) = handle.join() {
                        for (idx, val) in block_out.into_iter().enumerate() {
                            let b = b_start + idx / count;
                            let local_f = idx % count;
                            harmonic[local_f * bins + b] = val;
                        }
                    }
                }
            });
        }

        // 2b. Percussive frequency median, local spectral flatness, and voice
        //     evidence per frame in parallel.
        {
            let p_workers = workers.clamp(1, count.max(1));
            let block = ceil_div(count, p_workers).max(1);
            let mid_ring_ref = &mid_ring;
            let spec_ring_ref = &spec_ring;
            let harmonic_ref = &harmonic;
            let freq_width = policy.hpss_freq_width;
            let mask_strength = policy.mask_strength;
            let center_w = policy.voice_center_weight;
            let tonal_w = policy.voice_tonality_weight;
            std::thread::scope(|scope| {
                let mut handles = Vec::with_capacity(p_workers);
                let mut rest_p = &mut percussive[..];
                let mut rest_fl = &mut flatness[..];
                let mut rest_v = &mut voice[..];
                let mut local_start = 0usize;
                while local_start < count {
                    let local_end = (local_start + block).min(count);
                    let slice_len = (local_end - local_start) * bins;
                    let (hp, tp) = rest_p.split_at_mut(slice_len);
                    let (hfl, tfl) = rest_fl.split_at_mut(slice_len);
                    let (hv, tv) = rest_v.split_at_mut(slice_len);
                    rest_p = tp;
                    rest_fl = tfl;
                    rest_v = tv;
                    handles.push(scope.spawn(move || {
                        for (offset, local_f) in (local_start..local_end).enumerate() {
                            let mid_row = &mid_ring_ref[emit_mid_offset + local_f];
                            let p_med = sliding_median(mid_row, freq_width);
                            let fl_row = local_flatness(mid_row, bins, bins);
                            let spec = &spec_ring_ref[local_f];
                            let out_base = offset * bins;
                            let h_base = local_f * bins;
                            hp[out_base..out_base + bins].copy_from_slice(&p_med);
                            hfl[out_base..out_base + bins].copy_from_slice(&fl_row);
                            for b in 0..bins {
                                let tonality = 1.0 - fl_row[b];
                                let centre = if channels > 1 {
                                    let l_re = spec.re[b];
                                    let l_im = spec.im[b];
                                    let r_re = spec.re[bins + b];
                                    let r_im = spec.im[bins + b];
                                    let diff = ((l_re - r_re) * (l_re - r_re)
                                        + (l_im - r_im) * (l_im - r_im))
                                        .sqrt();
                                    let total = (l_re * l_re + l_im * l_im).sqrt()
                                        + (r_re * r_re + r_im * r_im).sqrt();
                                    (1.0 - diff / (total + MAGNITUDE_FLOOR)).clamp(0.0, 1.0)
                                } else {
                                    let h = harmonic_ref[h_base + b];
                                    let p = p_med[b];
                                    sharpen(h / (h + p + MAGNITUDE_FLOOR), mask_strength)
                                };
                                hv[out_base + b] = voice_evidence(
                                    band_weights_ref[b],
                                    centre,
                                    tonality,
                                    center_w,
                                    tonal_w,
                                    mask_strength,
                                );
                            }
                        }
                    }));
                    local_start = local_end;
                }
                for handle in handles {
                    let _ = handle.join();
                }
            });
        }

        // 3. Parallel IFFT + overlap-add synthesis for every requested stem.
        let chunk_out_len = (count - 1) * hop + n;
        let is_last_chunk = emit_end == total_stft_frames;
        let completed_len = if is_last_chunk {
            chunk_out_len
        } else {
            count * hop
        };
        let padded_start = emit_start * hop;
        let padded_end = padded_start + completed_len;
        let seg_start = padded_start.max(pad);
        let seg_end = padded_end.min(pad + source_frames);
        let emit_real_frames = seg_end.saturating_sub(seg_start);

        acc_re.resize(chunk_out_len, 0.0);
        acc_en.resize(chunk_out_len, 0.0);

        let harmonic_ref = &harmonic;
        let percussive_ref = &percussive;
        let flatness_ref = &flatness;
        let voice_ref = &voice;
        let spec_ring_ref = &spec_ring;

        for (stem_idx, &stem) in stems.iter().enumerate() {
            if emit_real_frames > 0 {
                stem_chunks[stem_idx].resize(emit_real_frames * channels, 0.0);
            } else {
                stem_chunks[stem_idx].clear();
            }
            for c in 0..channels {
                acc_re.fill(0.0);
                acc_en.fill(0.0);
                if tail_len > 0 {
                    acc_re[..tail_len].copy_from_slice(&carry_re[stem_idx][c]);
                    acc_en[..tail_len].copy_from_slice(&carry_en[stem_idx][c]);
                }

                let s_workers = workers.clamp(1, count.max(1));
                let block = ceil_div(count, s_workers).max(1);
                std::thread::scope(|scope| {
                    let mut handles = Vec::with_capacity(s_workers);
                    let mut w_start = 0usize;
                    while w_start < count {
                        let w_end = (w_start + block).min(count);
                        handles.push(scope.spawn(move || {
                            let w_count = w_end - w_start;
                            let w_len = (w_count - 1) * hop + n;
                            let mut local_re = vec![0.0f64; w_len];
                            let mut local_en = vec![0.0f64; w_len];
                            let mut buf_re = vec![0.0f64; n];
                            let mut buf_im = vec![0.0f64; n];
                            for local_f in w_start..w_end {
                                let spec = &spec_ring_ref[local_f];
                                let spec_base = c * bins;
                                let ev_base = local_f * bins;
                                for b in 0..bins {
                                    let g = stem_gain_for_policy(
                                        stem,
                                        policy,
                                        b,
                                        sample_rate,
                                        harmonic_ref[ev_base + b],
                                        percussive_ref[ev_base + b],
                                        voice_ref[ev_base + b],
                                        flatness_ref[ev_base + b],
                                        rep_scales_ref[b],
                                    );
                                    buf_re[b] = spec.re[spec_base + b] * g;
                                    buf_im[b] = spec.im[spec_base + b] * g;
                                }
                                for b in 1..=half_bins {
                                    buf_re[n - b] = buf_re[b];
                                    buf_im[n - b] = -buf_im[b];
                                }
                                inverse_transform_in_place(&mut buf_re, &mut buf_im);
                                let dst_base = (local_f - w_start) * hop;
                                for j in 0..n {
                                    let w = window_ref[j];
                                    local_re[dst_base + j] += w * buf_re[j];
                                    local_en[dst_base + j] += w * w;
                                }
                            }
                            (w_start * hop, local_re, local_en)
                        }));
                        w_start = w_end;
                    }
                    for handle in handles {
                        if let Ok((base, local_re, local_en)) = handle.join() {
                            for i in 0..local_re.len() {
                                acc_re[base + i] += local_re[i];
                                acc_en[base + i] += local_en[i];
                            }
                        }
                    }
                });

                if emit_real_frames > 0 {
                    let out = &mut stem_chunks[stem_idx];
                    for p in seg_start..seg_end {
                        let k = p - padded_start;
                        let rel = p - seg_start;
                        out[rel * channels + c] = (acc_re[k] / acc_en[k].max(1.0e-8)) as f32;
                    }
                }
                if !is_last_chunk && tail_len > 0 {
                    carry_re[stem_idx][c]
                        .copy_from_slice(&acc_re[completed_len..completed_len + tail_len]);
                    carry_en[stem_idx][c]
                        .copy_from_slice(&acc_en[completed_len..completed_len + tail_len]);
                }
            }
        }

        // 4. Emit real aligned source + stem chunks to caller.
        if emit_real_frames > 0 {
            let real_start = seg_start - pad;
            let real_end = seg_end - pad;
            let lo = (real_start - pcm_base_frame) * channels;
            let hi = (real_end - pcm_base_frame) * channels;
            on_chunk(&pcm_buf[lo..hi], &stem_chunks)?;
            next_real_emit = real_end;
        }

        // 5. Recycle consumed `spec_ring` frames and drain consumed PCM.
        for _ in 0..count {
            if let Some(old_spec) = spec_ring.pop_front() {
                spec_pool.push(old_spec);
            }
        }
        let next_stft_real = (next_analyze_frame * hop).saturating_sub(pad);
        let safe_drop = next_real_emit.min(next_stft_real).min(source_frames);
        if safe_drop > pcm_base_frame {
            let drop_frames = (safe_drop - pcm_base_frame).min(pcm_buf.len() / channels);
            pcm_buf.drain(..drop_frames * channels);
            pcm_base_frame += drop_frames;
        }

        emit_start = emit_end;
    }

    Ok(StreamingSeparationReport {
        frames_analysed: total_stft_frames,
        bins,
        window_frames: chunk_frames,
        repetition: StreamingRepetitionSummary {
            period_frames: rep_period_frames,
            period_seconds: rep_period_seconds,
            mean_similarity: rep_mean_similarity,
            profile: rep_profile,
        },
    })
}

/// Streaming measurement of per-stem written-signal levels and informational
/// whole-signal reconstruction covers, holding only one bounded window in RAM.
pub fn analyze_streaming<S: PcmFrameSource>(
    source: &mut S,
    policy: &SeparationPolicy,
    stems: &[Stem],
    workers: usize,
    window_frames: usize,
) -> R<(
    StreamingSeparationReport,
    Vec<StemLevelSummary>,
    Vec<ReconstructionCover>,
)> {
    let source_frames = source.total_frames();
    let channels = source.channels().max(1);
    let total_samples = source_frames.saturating_mul(channels);

    let mut peaks = vec![0.0f64; stems.len()];
    let mut sum_sqs = vec![0.0f64; stems.len()];
    let mut unclipped_peaks = vec![0.0f64; stems.len()];
    let mut clipped_counts = vec![0u64; stems.len()];

    let active_covers: Vec<(&'static [Stem], Vec<usize>)> = policy
        .stem_mode
        .partition_covers()
        .iter()
        .filter_map(|&cover| {
            let mut indices = Vec::with_capacity(cover.len());
            for &required in cover {
                let pos = stems.iter().position(|&s| s == required)?;
                indices.push(pos);
            }
            Some((cover, indices))
        })
        .collect();

    let mut cover_max_err = vec![0.0f64; active_covers.len()];
    let mut cover_sum_err_sq = vec![0.0f64; active_covers.len()];
    let mut sum_src_sq = 0.0f64;
    let mut cover_sums: Vec<Vec<f64>> = vec![Vec::new(); active_covers.len()];

    let report = stream_separate(
        source,
        policy,
        stems,
        workers,
        window_frames,
        |src_chunk, stem_chunks| {
            let len = src_chunk.len();
            for buf in &mut cover_sums {
                buf.clear();
                buf.resize(len, 0.0f64);
            }
            for (stem_idx, chunk) in stem_chunks.iter().enumerate() {
                for (i, &raw_f32) in chunk.iter().enumerate() {
                    let raw = f64::from(raw_f32);
                    let raw_abs = raw.abs();
                    if raw_abs.is_finite() && raw_abs > unclipped_peaks[stem_idx] {
                        unclipped_peaks[stem_idx] = raw_abs;
                    }
                    let written = if raw.is_finite() {
                        if raw_abs > 1.0 {
                            clipped_counts[stem_idx] += 1;
                        }
                        raw.clamp(-1.0, 1.0)
                    } else {
                        clipped_counts[stem_idx] += 1;
                        0.0
                    };
                    let w_abs = written.abs();
                    if w_abs > peaks[stem_idx] {
                        peaks[stem_idx] = w_abs;
                    }
                    sum_sqs[stem_idx] += written * written;
                    for (cover_idx, (_, indices)) in active_covers.iter().enumerate() {
                        if indices.contains(&stem_idx) {
                            cover_sums[cover_idx][i] += written;
                        }
                    }
                }
            }
            for (i, &src_sample) in src_chunk.iter().enumerate() {
                let s = f64::from(src_sample);
                sum_src_sq += s * s;
                for (cover_idx, sum_buf) in cover_sums.iter().enumerate() {
                    let diff = sum_buf[i] - s;
                    let err = diff.abs();
                    if err > cover_max_err[cover_idx] {
                        cover_max_err[cover_idx] = err;
                    }
                    cover_sum_err_sq[cover_idx] += diff * diff;
                }
            }
            Ok(())
        },
    )?;

    let denom = total_samples.max(1) as f64;
    let levels = stems
        .iter()
        .enumerate()
        .map(|(idx, &stem)| StemLevelSummary {
            stem,
            peak: peaks[idx],
            rms: (sum_sqs[idx] / denom).sqrt(),
            unclipped_peak: unclipped_peaks[idx],
            clipped: clipped_counts[idx] > 0,
            clipped_samples: clipped_counts[idx],
        })
        .collect();

    let covers = active_covers
        .iter()
        .enumerate()
        .map(|(idx, (cover, _))| {
            let max_abs_error = cover_max_err[idx];
            let relative_rms_error = if sum_src_sq > 0.0 {
                (cover_sum_err_sq[idx] / sum_src_sq).sqrt()
            } else {
                0.0
            };
            ReconstructionCover {
                stems: cover.iter().map(|s| s.name()).collect(),
                max_abs_error,
                relative_rms_error,
                within_tolerance: max_abs_error <= RECONSTRUCTION_TOLERANCE,
            }
        })
        .collect();

    Ok((report, levels, covers))
}
