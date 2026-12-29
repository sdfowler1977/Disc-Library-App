//! The separation core: the classical signal methods that turn one mixed
//! track into a set of stems, built entirely on [`super::dsp`].
//!
//! Four methods carry the work, and every one of them is implemented from
//! first principles in this crate:
//!
//! * **Stereo centre/side analysis.** A cell whose left and right channels
//!   are alike (small side energy over mid energy) sits in the stereo
//!   centre, where a lead vocal normally sits. The `center_width` knob
//!   names how wide that centre acceptance band is.
//! * **Harmonic/percussive component separation (HPCP).** A median filter
//!   along the time axis keeps the sustained harmonic content; a median
//!   filter along the frequency axis keeps the broadband percussive
//!   content. The two estimates split every cell into a harmonic share and
//!   a percussive share.
//! * **Repeating-background separation.** The autocorrelation of each
//!   cell's magnitude envelope measures how periodic the background bed is.
//!   A repeating percussive pattern is a drum loop, so the repetition score
//!   strengthens the drums claim on cells that repeat.
//! * **Soft spectral masks.** The four stem claims are sharpened by the
//!   separation strength, smoothed by the mask softness, and renormalised
//!   so every cell partitions its energy exactly: vocals plus the
//!   instrumental complement sum to one, and vocals plus drums, bass and
//!   other sum to one. Masked spectra re-synthesised and summed through
//!   overlap-add therefore return the mixture within rounding.
//!
//! The track is processed in fixed-size chunks with analysis context on
//! both sides of every kept region, so the median filters see the same
//! neighbours they would see over the whole file and memory stays bounded.
//! Chunks run through the shared compute topology and are assembled in
//! order, which makes the whole run deterministic.

use crate::audio_track_splitter::audio_codecs::PcmTrack;
use crate::media_pipeline::compute::parallel_map;
use crate::stem_separation::dsp::{self, ChannelAnalysis, FftPlan, R};

/// The number of samples one processing chunk keeps, about 47 seconds at
/// 44.1 kHz. Chunks carry analysis context on both sides so the median
/// filters see their full neighbourhoods.
pub const CHUNK_SAMPLES: usize = 1 << 21;
/// The loudest median kernel the settings accept, in frames.
pub const MAX_KERNEL: usize = 63;
/// The largest lag the repetition analysis scans, in frames: a period of
/// about a second and a half at the analysis rate, which covers drum loops
/// and repeating beds without scanning the whole chunk.
pub const REP_MAX_LAG: usize = 64;
/// The reconstruction tolerance the product reports against: the sum of a
/// full stem partition returns the mixture within this peak error.
pub const RECONSTRUCTION_TOLERANCE: f64 = 1.0e-3;

/// One of the five stems a mixed track splits into.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum StemId {
    /// The lead vocal, isolated from the stereo centre.
    Vocals,
    /// Everything but the vocal: the karaoke or instrumental backing.
    Instrumental,
    /// The broadband percussive content, drum loops included.
    Drums,
    /// The low-frequency content: bass guitar, bass synth and kick body.
    Bass,
    /// The remaining background: sustained off-centre and repeating beds.
    Other,
}

impl StemId {
    /// The five stems in the canonical order every result reports them in.
    pub const ALL: [StemId; 5] = [
        StemId::Vocals,
        StemId::Instrumental,
        StemId::Drums,
        StemId::Bass,
        StemId::Other,
    ];

    /// The stable name the operation accepts in requests and settings.
    pub fn key(self) -> &'static str {
        match self {
            StemId::Vocals => "vocals",
            StemId::Instrumental => "instrumental",
            StemId::Drums => "drums",
            StemId::Bass => "bass",
            StemId::Other => "other",
        }
    }

    /// The human name file names and reports carry.
    pub fn label(self) -> &'static str {
        match self {
            StemId::Vocals => "Vocals",
            StemId::Instrumental => "Instrumental",
            StemId::Drums => "Drums",
            StemId::Bass => "Bass",
            StemId::Other => "Other",
        }
    }

    /// Parse one stem name. `karaoke` is an accepted alias of `instrumental`.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "vocals" | "vocal" => Ok(StemId::Vocals),
            "instrumental" | "karaoke" => Ok(StemId::Instrumental),
            "drums" | "drum" => Ok(StemId::Drums),
            "bass" => Ok(StemId::Bass),
            "other" => Ok(StemId::Other),
            other => Err(format!(
                "stem_separation: unknown stem `{other}`; the stems are vocals, instrumental, drums, bass and other"
            )),
        }
    }
}

/// The validated knobs one separation run carries.
#[derive(Debug, Clone)]
pub struct SeparationPolicy {
    /// How strongly the masks commit to their decisions, in (0, 1]. The
    /// exponent applied to every mask is `1 / strength`, so a lower value
    /// sharpens the masks and a value of one leaves them as computed.
    pub strength: f32,
    /// How much the masks are smoothed across time and frequency, in
    /// [0, 1). Zero leaves every mask untouched.
    pub mask_softness: f32,
    /// The median kernel, in frames, along the time axis: the harmonic
    /// estimate. Odd, from 3 to 63.
    pub harmonic_kernel: usize,
    /// The median kernel, in frames, along the frequency axis: the
    /// percussive estimate. Odd, from 3 to 63.
    pub percussive_kernel: usize,
    /// How wide the stereo-centre acceptance band is, in (0, 1]. A cell
    /// whose side-to-mid energy ratio reaches this width leaves the centre.
    pub center_width: f32,
    /// The stems the run produces, in the canonical order, without repeats.
    pub stems: Vec<StemId>,
}

impl SeparationPolicy {
    /// The analysis context one chunk needs on each side, in samples: one
    /// full frame plus half of the widest median kernel in hops.
    pub fn chunk_pad(&self) -> usize {
        let kernel = self.harmonic_kernel.max(self.percussive_kernel);
        dsp::FRAME_SIZE + (kernel / 2) * dsp::HOP
    }
}

/// One produced stem: the stem identity and its interleaved samples.
#[derive(Debug, Clone)]
pub struct StemAudio {
    pub stem: StemId,
    /// Interleaved samples at the source rate and channel count.
    pub samples: Vec<f32>,
}

/// The outcome of one separation run.
#[derive(Debug, Clone)]
pub struct SeparationOutcome {
    /// The produced stems, in the policy's order.
    pub stems: Vec<StemAudio>,
    pub sample_rate: u32,
    pub channels: usize,
    pub frames: usize,
    /// The peak absolute difference between the sum of the produced stems
    /// and the mixture, for each full partition the selection covers: the
    /// vocals-plus-instrumental cover and the vocals-drums-bass-other
    /// cover. A cover that the selection does not fully contain reports
    /// no measurement.
    pub reconstruction: Vec<ReconstructionCheck>,
}

/// One measured partition cover: which stems were summed and how far the
/// sum sits from the mixture.
#[derive(Debug, Clone)]
pub struct ReconstructionCheck {
    /// The stem keys that were summed, in the canonical order.
    pub covers: Vec<&'static str>,
    /// The peak absolute sample difference against the mixture.
    pub max_error: f64,
    /// Whether the sum returns the mixture within the tolerance.
    pub within_tolerance: bool,
}

/// The per-cell mask set one chunk produces: four non-negative planes of
/// `frames * bins` cells that partition every cell exactly.
struct CellMasks {
    vocals: Vec<f32>,
    drums: Vec<f32>,
    bass: Vec<f32>,
    other: Vec<f32>,
}

/// Split one mixed track into the stems the policy selects.
///
/// The track keeps its sample rate, channel count and length; every stem
/// carries the same three. The run is deterministic: chunks are processed
/// through the shared compute topology and assembled in order.
pub fn separate(track: &PcmTrack, policy: &SeparationPolicy) -> R<SeparationOutcome> {
    if track.frames() == 0 {
        return Err("stem_separation: the mixed track carries no frames".into());
    }
    if policy.stems.is_empty() {
        return Err("stem_separation: the separation selects no stems".into());
    }
    let channels = track.channels.max(1);
    let sample_rate = track.sample_rate.max(1);
    // The frame count, not the interleaved buffer length: every span and
    // window offset below counts frames and indexes the interleaved buffer
    // as `(frame) * channels + channel`.
    let total = track.frames();
    let plan = FftPlan::new(dsp::FRAME_SIZE)?;
    let pad = policy.chunk_pad();

    // The chunk spans of the kept region, in samples.
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut start = 0usize;
    while start < total {
        let end = (start + CHUNK_SAMPLES).min(total);
        spans.push((start, end));
        start = end;
    }

    // One chunk task: analyse every channel of the chunk's analysis window,
    // compute the joint masks, and synthesise every selected stem over the
    // kept region. The analysis window reaches `pad` samples past both ends
    // of the kept region so the median filters and the overlap-add see the
    // same neighbours they would see over the whole file.
    let chunk_results = |chunk: &usize| -> R<Vec<Vec<Vec<f32>>>> {
        let (kept_start, kept_end) = spans[*chunk];
        let window_start = kept_start.saturating_sub(pad);
        let window_end = (kept_end + pad).min(total);
        let window_len = window_end - window_start;

        let mut windows: Vec<Vec<f32>> = Vec::with_capacity(channels);
        for channel in 0..channels {
            let mut window = Vec::with_capacity(window_len);
            let base = channel;
            for index in 0..window_len {
                window.push(track.samples[(window_start + index) * channels + base]);
            }
            windows.push(window);
        }

        let mut analyses: Vec<ChannelAnalysis> = Vec::with_capacity(channels);
        for window in &windows {
            analyses.push(dsp::analyse_channel(window, &plan));
        }

        let masks = compute_masks(&analyses, sample_rate, policy)?;
        let kept = kept_end - kept_start;

        // Instrumental is the exact complement of the processed vocal mask.
        let mut instrumental = vec![0.0f32; masks.vocals.len()];
        for (slot, value) in instrumental.iter_mut().zip(masks.vocals.iter()) {
            *slot = 1.0 - value;
        }

        let mut produced: Vec<Vec<Vec<f32>>> = Vec::with_capacity(policy.stems.len());
        for &stem in &policy.stems {
            let mask = match stem {
                StemId::Vocals => &masks.vocals,
                StemId::Instrumental => &instrumental,
                StemId::Drums => &masks.drums,
                StemId::Bass => &masks.bass,
                StemId::Other => &masks.other,
            };
            let mut per_channel: Vec<Vec<f32>> = Vec::with_capacity(channels);
            for analysis in &analyses {
                let masked_re = scale_spectrum(&analysis.re, mask);
                let masked_im = scale_spectrum(&analysis.im, mask);
                let channel_samples =
                    dsp::synthesise_channel(analysis, &plan, &masked_re, &masked_im);
                // Keep only the region this chunk owns: the analysis window
                // reaches `pad` samples before the kept region, so the kept
                // region starts at that offset inside the reconstruction.
                let offset = kept_start.saturating_sub(window_start);
                per_channel.push(channel_samples[offset..offset + kept].to_vec());
            }
            produced.push(per_channel);
        }
        Ok(produced)
    };

    let chunk_indices: Vec<usize> = (0..spans.len()).collect();
    let topology = dsp::compute_topology();
    let (per_chunk, _receipt) = parallel_map(
        &topology,
        "stem_separation.chunk",
        &chunk_indices,
        |chunk| chunk_results(chunk),
    );

    // The chunk results come back in span order; a failed chunk fails the
    // whole run, because a half-separated track is not a result.
    let mut chunks: Vec<Vec<Vec<Vec<f32>>>> = Vec::with_capacity(per_chunk.len());
    for result in per_chunk {
        chunks.push(result.map_err(|error| {
            format!("stem_separation: a processing chunk failed: {error}")
        })?);
    }

    // Assemble the stems in order: every chunk contributed one slice per
    // stem per channel, and the slices concatenate in span order.
    let mut stems: Vec<StemAudio> = Vec::with_capacity(policy.stems.len());
    for (stem_index, &stem) in policy.stems.iter().enumerate() {
        let mut interleaved = vec![0.0f32; total * channels];
        for (chunk_index, chunk) in chunks.iter().enumerate() {
            let (kept_start, kept_end) = spans[chunk_index];
            let kept = kept_end - kept_start;
            for (channel, samples) in chunk[stem_index].iter().enumerate() {
                for frame in 0..kept {
                    interleaved[(kept_start + frame) * channels + channel] =
                        samples[frame];
                }
            }
        }
        stems.push(StemAudio {
            stem,
            samples: interleaved,
        });
    }

    // Measure the partition covers the selection fully contains.
    let mut reconstruction = Vec::new();
    let selected = &policy.stems;
    if selected.contains(&StemId::Vocals) && selected.contains(&StemId::Instrumental) {
        reconstruction.push(cover_error(
            &stems,
            track,
            &[StemId::Vocals, StemId::Instrumental],
        ));
    }
    if selected.contains(&StemId::Vocals)
        && selected.contains(&StemId::Drums)
        && selected.contains(&StemId::Bass)
        && selected.contains(&StemId::Other)
    {
        reconstruction.push(cover_error(
            &stems,
            track,
            &[StemId::Vocals, StemId::Drums, StemId::Bass, StemId::Other],
        ));
    }

    Ok(SeparationOutcome {
        stems,
        sample_rate,
        channels,
        frames: track.frames(),
        reconstruction,
    })
}

/// Sum the named stems and measure the peak absolute difference against the
/// mixture.
fn cover_error(stems: &[StemAudio], track: &PcmTrack, cover: &[StemId]) -> ReconstructionCheck {
    let mut summed = vec![0.0f64; track.samples.len()];
    let mut covers = Vec::with_capacity(cover.len());
    for &stem in cover {
        covers.push(stem.key());
        if let Some(audio) = stems.iter().find(|audio| audio.stem == stem) {
            for (slot, &value) in summed.iter_mut().zip(audio.samples.iter()) {
                *slot += f64::from(value);
            }
        }
    }
    let mut max_error = 0.0f64;
    for (slot, &value) in summed.iter().zip(track.samples.iter()) {
        let error = (slot - f64::from(value)).abs();
        if error > max_error {
            max_error = error;
        }
    }
    ReconstructionCheck {
        covers,
        max_error,
        within_tolerance: max_error <= RECONSTRUCTION_TOLERANCE,
    }
}

/// Multiply one spectrum plane by a mask plane, element by element.
fn scale_spectrum(spectrum: &[f32], mask: &[f32]) -> Vec<f32> {
    spectrum
        .iter()
        .zip(mask.iter())
        .map(|(&value, &weight)| value * weight)
        .collect()
}

/// Compute the four mask planes for one chunk of the track.
///
/// Every step is deterministic and every mask stays inside [0, 1]; the four
/// planes partition each cell exactly before and after sharpening,
/// smoothing and renormalisation.
fn compute_masks(
    analyses: &[ChannelAnalysis],
    sample_rate: u32,
    policy: &SeparationPolicy,
) -> R<CellMasks> {
    let first = analyses
        .first()
        .ok_or("stem_separation: the analysis produced no channel")?;
    let frames = first.frames;
    let bins = first.bins;
    let cells = frames * bins;
    let channels = analyses.len().max(1);

    // HPCP: the harmonic estimate is the median along time, the percussive
    // estimate the median along frequency of the harmonic residual. Every
    // plane is deterministic and ordered by channel.
    let mut harmonic_planes: Vec<Vec<f32>> = Vec::with_capacity(channels);
    for analysis in analyses {
        harmonic_planes.push(dsp::median_filter_time(
            &analysis.mag,
            frames,
            bins,
            policy.harmonic_kernel,
        ));
    }

    let mut percussive_planes: Vec<Vec<f32>> = Vec::with_capacity(channels);
    for (channel, analysis) in analyses.iter().enumerate() {
        let residual: Vec<f32> = analysis
            .mag
            .iter()
            .zip(harmonic_planes[channel].iter())
            .map(|(&m, &h)| (m - h).abs())
            .collect();
        percussive_planes.push(dsp::median_filter_freq(
            &residual,
            frames,
            bins,
            policy.percussive_kernel,
        ));
    }

    // The repeating background: the autocorrelation of each channel's
    // magnitude envelope finds the dominant repetition period of the chunk
    // and scores how periodic every frequency bin is at that period. The
    // per-bin scores are averaged over channels into one periodicity profile.
    let mut repetition_profile = vec![0.0f64; bins];
    for analysis in analyses {
        let max_lag = REP_MAX_LAG.min(frames / 2).max(1);
        let (_period, similarity) =
            dsp::repetition_analysis(&analysis.mag, frames, bins, max_lag);
        for (slot, &value) in repetition_profile.iter_mut().zip(similarity.iter()) {
            *slot += f64::from(value);
        }
    }
    for value in repetition_profile.iter_mut() {
        *value = (*value / channels as f64).clamp(0.0, 1.0);
    }

    // The stereo-centre evidence comes from the first two channels: the mid
    // and side of every cell. A mono track has no side, so every cell of a
    // mono track sits in the centre by construction.
    let mut centre_weight = vec![1.0f32; cells];
    if channels >= 2 {
        let left = &analyses[0];
        let right = &analyses[1];
        for cell in 0..cells {
            let mid_re = (left.re[cell] + right.re[cell]) * 0.5;
            let mid_im = (left.im[cell] + right.im[cell]) * 0.5;
            let side_re = (left.re[cell] - right.re[cell]) * 0.5;
            let side_im = (left.im[cell] - right.im[cell]) * 0.5;
            let mid = (mid_re * mid_re + mid_im * mid_im).sqrt();
            let side = (side_re * side_re + side_im * side_im).sqrt();
            let ratio = side / (mid + 1.0e-9);
            centre_weight[cell] = (1.0 - ratio / policy.center_width).clamp(0.0, 1.0);
        }
    }

    // The frequency ramps: the vocal mask opens above the rumble band and
    // the bass claim closes above the bass harmonics.
    let nyquist = f64::from(sample_rate) * 0.5;
    let mut vocals = vec![0.0f32; cells];
    let mut drums = vec![0.0f32; cells];
    let mut bass = vec![0.0f32; cells];
    let mut other = vec![0.0f32; cells];
    for frame in 0..frames {
        for bin in 0..bins {
            let cell = frame * bins + bin;
            let bin_frequency = nyquist * bin as f64 / bins as f64;

            let mut harmonic_sum = 0.0f64;
            let mut percussive_sum = 0.0f64;
            for channel in 0..channels {
                harmonic_sum += f64::from(harmonic_planes[channel][cell]);
                percussive_sum += f64::from(percussive_planes[channel][cell]);
            }
            let harmonic_avg = (harmonic_sum / channels as f64).max(0.0);
            let percussive_avg = (percussive_sum / channels as f64).max(0.0);
            // The periodicity of the bin this cell sits in: a drum loop or a
            // repeating bed scores high here and strengthens the drums claim.
            let repetition_avg = repetition_profile[bin] as f32;
            let denominator = harmonic_avg + percussive_avg + 1.0e-9;
            let harmonic_share = (harmonic_avg / denominator) as f32;
            let percussive_share = (percussive_avg / denominator) as f32;

            // The vocal claim: centre-panned, harmonic and above the rumble.
            let vocal_low = ramp(bin_frequency, 60.0, 160.0);
            let vocal_claim = centre_weight[cell] * harmonic_share * vocal_low;

            // The bass claim: full below the bass harmonics, gone above.
            let bass_weight = 1.0 - ramp(bin_frequency, 120.0, 400.0);

            // The drums claim: the percussive share, strengthened where the
            // background repeats (a drum loop) and damped where it does not.
            let drums_score =
                (percussive_share * (0.6 + 0.8 * repetition_avg)).clamp(0.0, 1.0);

            let residual = 1.0 - vocal_claim;
            vocals[cell] = vocal_claim;
            drums[cell] = residual * drums_score;
            bass[cell] = residual * bass_weight * (1.0 - drums_score);
            other[cell] = residual * (1.0 - drums_score) * (1.0 - bass_weight);
        }
    }

    // Sharpen every mask by the strength exponent, then smooth by the softness
    // and renormalise so the four planes partition each cell exactly again.
    let exponent = 1.0 / policy.strength.clamp(f32::MIN_POSITIVE, 1.0);
    for plane in [&mut vocals, &mut drums, &mut bass, &mut other] {
        if exponent != 1.0 {
            for value in plane.iter_mut() {
                *value = value.clamp(0.0, 1.0).powf(exponent);
            }
        }
    }
    let time_window = (policy.mask_softness.clamp(0.0, 1.0) * 17.0).round() as usize + 1;
    let freq_window = (policy.mask_softness.clamp(0.0, 1.0) * 9.0).round() as usize + 1;
    for plane in [&mut vocals, &mut drums, &mut bass, &mut other] {
        dsp::smooth_mask(plane, frames, bins, time_window, freq_window);
    }
    for cell in 0..cells {
        let sum = vocals[cell] + drums[cell] + bass[cell] + other[cell];
        if sum > 1.0e-12 {
            vocals[cell] /= sum;
            drums[cell] /= sum;
            bass[cell] /= sum;
            other[cell] /= sum;
        } else {
            vocals[cell] = 0.0;
            drums[cell] = 0.0;
            bass[cell] = 0.0;
            other[cell] = 1.0;
        }
    }

    Ok(CellMasks {
        vocals,
        drums,
        bass,
        other,
    })
}

/// A linear ramp from zero at `low` to one at `high`, clamped at both ends.
fn ramp(value: f64, low: f64, high: f64) -> f32 {
    if high <= low {
        return if value >= high { 1.0 } else { 0.0 };
    }
    ((value - low) / (high - low)).clamp(0.0, 1.0) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The click period in samples: eight analysis frames, so the repetition
    /// analysis sees a whole number of frame lags.
    const CLICK_PERIOD: usize = 8 * dsp::HOP;

    /// A stereo mixture of the four sources the separation must find: a
    /// centre-panned harmonic vocal stack, a centre-panned low bass tone,
    /// right-panned percussive clicks on a whole-frame period, and an
    /// off-centre sustained bed. `seconds` long.
    fn mixture(seconds: usize) -> PcmTrack {
        let rate = 44_100u32;
        let frames = seconds * rate as usize;
        let mut samples = vec![0.0f32; frames * 2];
        for index in 0..frames {
            let time = index as f32 / rate as f32;
            // The vocal: three harmonics, equally present in both channels.
            let vocal = 0.30f32
                * ((2.0 * std::f32::consts::PI * 220.0 * time).sin()
                    + 0.5 * (2.0 * std::f32::consts::PI * 440.0 * time).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 660.0 * time).sin());
            // The bass: 55 Hz, centre-panned like the vocal.
            let bass = 0.25 * (2.0 * std::f32::consts::PI * 55.0 * time).sin();
            // The bed: a sustained off-centre tone, split against the centre.
            let bed = 0.10 * (2.0 * std::f32::consts::PI * 880.0 * time).sin();
            // The clicks: short noise bursts on the right channel, one every
            // eight frames.
            let click = if index % CLICK_PERIOD < 220 {
                0.5 * (((index as u64).wrapping_mul(2654435761) as f32 / 4294967296.0) * 2.0
                    - 1.0)
            } else {
                0.0
            };
            let left = vocal + bass - 0.2 * bed;
            let right = vocal + bass + 0.2 * bed + click;
            samples[index * 2] = left;
            samples[index * 2 + 1] = right;
        }
        let mut track = PcmTrack::new(rate, 2, samples);
        track.bit_depth = 24;
        track
    }

    fn policy(stems: Vec<StemId>) -> SeparationPolicy {
        SeparationPolicy {
            strength: 1.0,
            mask_softness: 0.2,
            harmonic_kernel: 31,
            percussive_kernel: 17,
            center_width: 0.5,
            stems,
        }
    }

    /// The magnitude of one frequency in the mid channel of a stereo track,
    /// measured with a direct sum over at most one second.
    fn band_magnitude(samples: &[f32], rate: usize, frequency: f32) -> f64 {
        let count = (samples.len() / 2).min(rate);
        let mut re = 0.0;
        let mut im = 0.0;
        for index in 0..count {
            let angle = 2.0 * std::f32::consts::PI * frequency * (index as f32)
                / (rate as f32);
            let mid = (samples[2 * index] + samples[2 * index + 1]) * 0.5;
            re += f64::from(mid) * f64::from(angle.cos());
            im += f64::from(mid) * f64::from(angle.sin());
        }
        (re * re + im * im).sqrt() / count as f64
    }

    /// The mean absolute sample value inside the click windows of a stereo
    /// track, over the windows and outside them.
    fn click_density(samples: &[f32], inside: bool) -> f64 {
        let mut total = 0.0f64;
        let mut count = 0.0f64;
        for index in 0..samples.len() / 2 {
            let near_click = index % CLICK_PERIOD < 1100;
            if near_click == inside {
                total += samples[2 * index].abs() as f64;
                count += 1.0;
            }
        }
        total / count.max(1.0)
    }

    #[test]
    fn the_full_split_partitions_every_cell_and_returns_the_mixture() {
        let track = mixture(2);
        let outcome = separate(&track, &policy(StemId::ALL.to_vec())).expect("the split runs");
        assert_eq!(outcome.stems.len(), 5);
        assert_eq!(outcome.sample_rate, track.sample_rate);
        assert_eq!(outcome.channels, 2);
        assert_eq!(outcome.frames, track.frames());
        assert_eq!(outcome.reconstruction.len(), 2);
        for check in &outcome.reconstruction {
            assert!(
                check.within_tolerance,
                "the cover {:?} misses by {}",
                check.covers,
                check.max_error
            );
        }
    }

    #[test]
    fn every_stem_holds_its_own_source() {
        let track = mixture(2);
        let outcome =
            separate(&track, &policy(StemId::ALL.to_vec())).expect("the split runs");
        let stem = |id: StemId| -> &StemAudio {
            outcome
                .stems
                .iter()
                .find(|audio| audio.stem == id)
                .expect("the stem was produced")
        };
        let rate = track.sample_rate as usize;

        // The vocal stem holds the 220 Hz centre tone and not the 55 Hz bass.
        let vocal_220 = band_magnitude(&stem(StemId::Vocals).samples, rate, 220.0);
        let vocal_55 = band_magnitude(&stem(StemId::Vocals).samples, rate, 55.0);
        assert!(
            vocal_220 > vocal_55 * 2.0,
            "the vocal stem holds {} at 220 Hz but {} at 55 Hz",
            vocal_220,
            vocal_55
        );
        // It also keeps most of the mixture's 220 Hz tone, and the
        // instrumental complement keeps less of it.
        let mix_220 = band_magnitude(&track.samples, rate, 220.0);
        assert!(
            vocal_220 > 0.5 * mix_220,
            "the vocal stem kept {} of the mixture's {}",
            vocal_220,
            mix_220
        );
        let karaoke_220 = band_magnitude(&stem(StemId::Instrumental).samples, rate, 220.0);
        assert!(
            karaoke_220 < 0.5 * mix_220,
            "the instrumental stem kept {} of the mixture's {}",
            karaoke_220,
            mix_220
        );

        // The bass stem holds the 55 Hz tone and not the 220 Hz vocal.
        let bass_55 = band_magnitude(&stem(StemId::Bass).samples, rate, 55.0);
        let bass_220 = band_magnitude(&stem(StemId::Bass).samples, rate, 220.0);
        assert!(
            bass_55 > bass_220,
            "the bass stem holds {} at 55 Hz but {} at 220 Hz",
            bass_55,
            bass_220
        );

        // The drums stem concentrates on the click windows.
        let drums = &stem(StemId::Drums).samples;
        let inside = click_density(drums, true);
        let outside = click_density(drums, false);
        assert!(
            inside > 4.0 * outside.max(1.0e-9),
            "the drums stem density inside the clicks is {inside} against {outside}"
        );

        // The off-centre bed lands in the other stem, not in the vocal.
        let bed_other = band_magnitude(&stem(StemId::Other).samples, rate, 880.0);
        let bed_vocal = band_magnitude(&stem(StemId::Vocals).samples, rate, 880.0);
        assert!(
            bed_other > bed_vocal,
            "the bed at 880 Hz reads {} in other but {} in vocals",
            bed_other,
            bed_vocal
        );
    }

    #[test]
    fn the_run_is_deterministic() {
        let track = mixture(1);
        let whole = separate(&track, &policy(vec![StemId::Vocals, StemId::Instrumental]))
            .expect("whole run");
        let again = separate(&track, &policy(vec![StemId::Vocals, StemId::Instrumental]))
            .expect("repeat run");
        assert_eq!(whole.stems[0].samples, again.stems[0].samples);
        assert_eq!(whole.stems[1].samples, again.stems[1].samples);
    }

    #[test]
    fn the_chunk_boundary_does_not_leak_into_the_result() {
        // A fifty second run spans two chunks; a forty-nine second run of the
        // same opening content must produce bit-identical samples across the
        // whole first chunk, which proves the chunking neither leaks across
        // the boundary nor misassembles the kept region.
        let long = mixture(50);
        let short = mixture(49);
        let long_out = separate(&long, &policy(vec![StemId::Vocals])).expect("long run");
        let short_out =
            separate(&short, &policy(vec![StemId::Vocals])).expect("short run");
        let boundary = CHUNK_SAMPLES;
        assert!(boundary * 2 <= long_out.stems[0].samples.len());
        assert!(boundary * 2 <= short_out.stems[0].samples.len());
        assert_eq!(
            &long_out.stems[0].samples[..boundary * 2],
            &short_out.stems[0].samples[..boundary * 2],
            "the chunk boundary leaks into the result"
        );
    }

    #[test]
    fn a_multi_chunk_run_still_returns_the_mixture() {
        // The fifty second run spans two chunks; the full split of it must
        // still return the mixture through both partition covers, which
        // proves the overlap-add and the assembly survive the chunking.
        let track = mixture(50);
        let outcome = separate(&track, &policy(StemId::ALL.to_vec())).expect("the split runs");
        assert_eq!(outcome.reconstruction.len(), 2);
        for check in &outcome.reconstruction {
            assert!(
                check.within_tolerance,
                "the multi-chunk cover {:?} misses by {}",
                check.covers,
                check.max_error
            );
        }
    }

    #[test]
    fn a_mono_track_separates_without_a_side_channel() {
        let mut track = mixture(1);
        let mono: Vec<f32> = track
            .samples
            .chunks(2)
            .map(|pair| (pair[0] + pair[1]) * 0.5)
            .collect();
        track.samples = mono;
        track.channels = 1;
        let outcome = separate(&track, &policy(StemId::ALL.to_vec())).expect("mono runs");
        assert_eq!(outcome.channels, 1);
        for check in &outcome.reconstruction {
            assert!(
                check.within_tolerance,
                "the mono cover misses by {}",
                check.max_error
            );
        }
    }

    #[test]
    fn stem_names_parse_with_the_karaoke_alias() {
        assert_eq!(StemId::parse("Vocals").unwrap(), StemId::Vocals);
        assert_eq!(StemId::parse("karaoke").unwrap(), StemId::Instrumental);
        assert_eq!(StemId::parse(" instrumental ").unwrap(), StemId::Instrumental);
        assert!(StemId::parse("guitars").is_err());
    }

    #[test]
    fn debug_partition_and_cover() {
        let track = mixture(1);
        let policy = policy(StemId::ALL.to_vec());
        let plan = FftPlan::new(dsp::FRAME_SIZE).unwrap();
        let mut analyses = Vec::new();
        for channel in 0..track.channels {
            let mut window = Vec::new();
            for index in 0..track.frames() {
                window.push(track.samples[index * track.channels + channel]);
            }
            analyses.push(dsp::analyse_channel(&window, &plan));
        }
        let masks = compute_masks(&analyses, track.sample_rate, &policy).unwrap();
        let mut worst_partition = 0.0f32;
        for cell in 0..masks.vocals.len() {
            let sum =
                masks.vocals[cell] + masks.drums[cell] + masks.bass[cell] + masks.other[cell];
            worst_partition = worst_partition.max((sum - 1.0).abs());
        }
        eprintln!("worst partition error: {worst_partition}");

        let instrumental: Vec<f32> = masks.vocals.iter().map(|value| 1.0 - value).collect();
        let mut per_channel_sum = vec![vec![0.0f64; track.frames()]; track.channels];
        for mask in [&masks.vocals, &instrumental] {
            for (channel, analysis) in analyses.iter().enumerate() {
                let masked_re = scale_spectrum(&analysis.re, mask);
                let masked_im = scale_spectrum(&analysis.im, mask);
                let samples = dsp::synthesise_channel(analysis, &plan, &masked_re, &masked_im);
                for (slot, &value) in per_channel_sum[channel]
                    .iter_mut()
                    .zip(samples.iter())
                {
                    *slot += f64::from(value);
                }
            }
        }
        let mut worst = 0.0f64;
        let mut worst_index = 0usize;
        for frame in 0..track.frames() {
            for channel in 0..track.channels {
                let error = (per_channel_sum[channel][frame]
                    - f64::from(track.samples[frame * track.channels + channel]))
                .abs();
                if error > worst {
                    worst = error;
                    worst_index = frame * track.channels + channel;
                }
            }
        }
        eprintln!(
            "worst cover error: {worst} at sample {} (frame {}, channel {})",
            worst_index,
            worst_index / track.channels,
            worst_index % track.channels
        );

        // The unmasked baseline: the same synthesis over the raw spectrum.
        let mut unmasked = vec![vec![0.0f64; track.frames()]; track.channels];
        for (channel, analysis) in analyses.iter().enumerate() {
            let samples = dsp::synthesise_channel(analysis, &plan, &analysis.re, &analysis.im);
            for (slot, &value) in unmasked[channel].iter_mut().zip(samples.iter()) {
                *slot += f64::from(value);
            }
        }
        let mut worst_plain = 0.0f64;
        let mut worst_plain_index = 0usize;
        for frame in 0..track.frames() {
            for channel in 0..track.channels {
                let error =
                    (unmasked[channel][frame] - f64::from(track.samples[frame * track.channels + channel]))
                        .abs();
                if error > worst_plain {
                    worst_plain = error;
                    worst_plain_index = frame * track.channels + channel;
                }
            }
        }
        eprintln!(
            "worst unmasked error: {worst_plain} at sample {} (frame {}, channel {})",
            worst_plain_index,
            worst_plain_index / track.channels,
            worst_plain_index % track.channels
        );

        // The linearity residual: cover minus the unmasked baseline.
        let mut worst_linear = 0.0f64;
        for frame in 0..track.frames() {
            for channel in 0..track.channels {
                let residual = (per_channel_sum[channel][frame] - unmasked[channel][frame]).abs();
                worst_linear = worst_linear.max(residual);
            }
        }
        eprintln!("worst linearity residual: {worst_linear}");

        // The top unmasked error positions, to see whether the error clusters
        // at the click boundaries (every CLICK_PERIOD samples) or is spread.
        let mut errors: Vec<(f64, usize, usize)> = Vec::new();
        for frame in 0..track.frames() {
            for channel in 0..track.channels {
                let error =
                    (unmasked[channel][frame] - f64::from(track.samples[frame * 2 + channel]))
                        .abs();
                errors.push((error, frame, channel));
            }
        }
        errors.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (error, frame, channel) in errors.iter().take(10) {
            eprintln!(
                "unmasked error {error} at frame {frame} (mod {period}) channel {channel}",
                period = CLICK_PERIOD
            );
        }

        // Control: the same right-channel tones with the clicks removed. If
        // the round-trip is exact here, the clicks are what breaks it.
        let rate = 44_100.0f32;
        let mut no_click: Vec<f32> = Vec::with_capacity(track.frames());
        for index in 0..track.frames() {
            let time = index as f32 / rate;
            let vocal = 0.30f32
                * ((2.0 * std::f32::consts::PI * 220.0 * time).sin()
                    + 0.5 * (2.0 * std::f32::consts::PI * 440.0 * time).sin()
                    + 0.25 * (2.0 * std::f32::consts::PI * 660.0 * time).sin());
            let bass = 0.25 * (2.0 * std::f32::consts::PI * 55.0 * time).sin();
            let bed = 0.02 * (2.0 * std::f32::consts::PI * 880.0 * time).sin();
            no_click.push(vocal + bass + bed);
        }
        let control_analysis = dsp::analyse_channel(&no_click, &plan);
        let control = dsp::synthesise_channel(
            &control_analysis,
            &plan,
            &control_analysis.re,
            &control_analysis.im,
        );
        let mut worst_control = 0.0f32;
        for index in 0..no_click.len() {
            worst_control = worst_control.max((control[index] - no_click[index]).abs());
        }
        eprintln!("worst click-free control error: {worst_control}");

        // For every channel-1 frame, verify the synthesis FFT round-trip:
        // mirror the stored half-spectrum, invert it, and compare against the
        // windowed analysis frame computed directly. A large mismatch on a
        // click-straddling frame localises the fault to the transform.
        {
            let analysis = &analyses[1];
            let frame = dsp::FRAME_SIZE;
            let bins = analysis.bins;
            let hop = analysis.hop;
            let pad = analysis.pad;
            let mut padded = vec![0.0f32; (analysis.frames - 1) * hop + frame];
            for index in 0..track.frames() {
                padded[pad + index] = track.samples[index * 2 + 1];
            }
            let mut worst_roundtrip = 0.0f32;
            let mut worst_frame = 0usize;
            let mut worst_slot = 0usize;
            let mut spectrum_re = vec![0.0f32; frame];
            let mut spectrum_im = vec![0.0f32; frame];
            for f in 0..analysis.frames {
                let start = f * hop;
                let mut vr = vec![0.0f32; frame];
                for slot in 0..frame {
                    vr[slot] = padded[start + slot] * analysis.window[slot];
                }
                spectrum_re[0] = analysis.re[f * bins];
                spectrum_im[0] = 0.0;
                spectrum_re[bins - 1] = analysis.re[f * bins + bins - 1];
                spectrum_im[bins - 1] = 0.0;
                for bin in 1..bins - 1 {
                    spectrum_re[bin] = analysis.re[f * bins + bin];
                    spectrum_im[bin] = analysis.im[f * bins + bin];
                    spectrum_re[frame - bin] = spectrum_re[bin];
                    spectrum_im[frame - bin] = -spectrum_im[bin];
                }
                plan.inverse(&mut spectrum_re, &mut spectrum_im);
                for slot in 0..frame {
                    let error = (spectrum_re[slot] - vr[slot]).abs();
                    if error > worst_roundtrip {
                        worst_roundtrip = error;
                        worst_frame = f;
                        worst_slot = slot;
                    }
                }
            }
            eprintln!(
                "worst channel-1 FFT round-trip error: {worst_roundtrip} at frame {worst_frame} slot {worst_slot}"
            );

            // Probe frame 42 directly: is the stored spectrum the DFT of the
            // windowed frame, and does the pure forward-then-inverse round
            // trip return the frame? Also probe the same frame with the click
            // samples zeroed, to isolate the click's effect on the transform.
            let f = 42usize;
            let start = f * hop;
            let mut vr = vec![0.0f32; frame];
            for slot in 0..frame {
                vr[slot] = padded[start + slot] * analysis.window[slot];
            }
            let mut dr = vr.clone();
            let mut di = vec![0.0f32; frame];
            plan.forward(&mut dr, &mut di);
            let mut worst_store = 0.0f32;
            for bin in 0..bins {
                worst_store = worst_store.max((dr[bin] - analysis.re[f * bins + bin]).abs());
                worst_store = worst_store.max((di[bin] - analysis.im[f * bins + bin]).abs());
            }
            eprintln!("frame 42 stored-vs-direct-DFT max diff: {worst_store}");

            let mut pr = dr.clone();
            let mut pi = di.clone();
            plan.inverse(&mut pr, &mut pi);
            let mut worst_pure = 0.0f32;
            for slot in 0..frame {
                worst_pure = worst_pure.max((pr[slot] - vr[slot]).abs());
            }
            eprintln!("frame 42 pure round-trip max diff: {worst_pure}");

            // The same frame with the click samples zeroed out.
            let mut vr_noclick = vec![0.0f32; frame];
            for slot in 0..frame {
                let abs_index = start + slot;
                let sample_index = abs_index.wrapping_sub(pad);
                let in_click = sample_index < track.frames() && sample_index % CLICK_PERIOD < 220;
                let sample = if sample_index < track.frames() && !in_click {
                    track.samples[sample_index * 2 + 1]
                } else {
                    // Re-derive the tone-only value so the control matches.
                    let time = sample_index as f32 / 44_100.0;
                    0.30f32
                        * ((2.0 * std::f32::consts::PI * 220.0 * time).sin()
                            + 0.5 * (2.0 * std::f32::consts::PI * 440.0 * time).sin()
                            + 0.25 * (2.0 * std::f32::consts::PI * 660.0 * time).sin())
                        + 0.25 * (2.0 * std::f32::consts::PI * 55.0 * time).sin()
                        + 0.02 * (2.0 * std::f32::consts::PI * 880.0 * time).sin()
                };
                vr_noclick[slot] = sample * analysis.window[slot];
            }
            let mut nrc = vr_noclick.clone();
            let mut nic = vec![0.0f32; frame];
            plan.forward(&mut nrc, &mut nic);
            plan.inverse(&mut nrc, &mut nic);
            let mut worst_noclick = 0.0f32;
            for slot in 0..frame {
                worst_noclick = worst_noclick.max((nrc[slot] - vr_noclick[slot]).abs());
            }
            eprintln!("frame 42 click-zeroed pure round-trip max diff: {worst_noclick}");
        }
    }
}