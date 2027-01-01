// Pure-Rust loudness measurement, true-peak limiting, dialogue compression
// and audio/video drift compensation for soundtracks held in memory.
//
// The loudness measurement follows the published recommendation for the
// K-weighting filter and the two-stage gating of the integrated loudness, so
// the answer matches what a broadcast delivery check would read. The
// true-peak path reconstructs the signal between samples before it looks for
// a peak, because a codec can push a peak past full scale in the space
// between two samples where the sample peak never sees it. The dialogue
// compressor is gentle on purpose: legacy tape and disc sources carry spoken
// word at a narrow level, and the compressor lifts the quiet syllables
// toward the loud ones instead of squashing the whole programme. The drift
// path watches the presentation timestamps of the sound and picture streams,
// separates a constant offset from a steady clock-rate error, and hands back
// an offset to subtract and a resample ratio that keeps the two in step for
// the whole programme.
//
// Nothing here reaches outside the process: the maths is plain floating
// point over slices, the channels are measured at the same time on separate
// cores and the results are put back together in order, so the answer does
// not depend on how many cores the machine has.
//
// The measurement and the processing chain are wired into the planner's
// encode: every restored soundtrack is decoded, measured, brought to the
// delivery target, compressed for dialogue and held under the true-peak
// ceiling before the encoder sees it, and the chapter cut reads its clock
// alignment through the drift tracker. The typed anchor, the seconds
// conversions and the resampler are marked dormant: they belong to a
// playback retiming stage that does not exist yet, and they stay in place
// for it rather than being removed.

use crate::media_pipeline::compute::parallel_map;
use disc_library::audio_restoration::{
    interpolation_phases, LIMITER_GUARD, OVERSAMPLE_HALF, OVERSAMPLE_PHASES, OVERSAMPLE_WIDTH,
};
use std::collections::VecDeque;

const PI: f64 = std::f64::consts::PI;

/// The high shelf of the loudness weighting: the published corner, resonance
/// and gain of the recommendation.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The low-frequency removal of the loudness weighting: the published corner
/// and resonance.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The offset every loudness reading carries, in loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The weight a surround channel carries in a loudness measurement.
#[cfg(test)]
const SURROUND_WEIGHT: f64 = 1.41;

/// The absolute gate of the measurement, in loudness units.
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the gated average.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// The published coefficients of the weighting filter at forty-eight kHz, the
/// rate the product's sound tracks carry. The derived coefficients at any
/// other rate are close to these but not exact, so the published pair is
/// held for the rate the product actually runs.
const PUBLISHED_SHELF: [f64; 5] = [
    1.53512485958697,
    -2.69169618940638,
    1.19839281085285,
    -1.69065929318241,
    0.73248077421585,
];
const PUBLISHED_RUMBLE: [f64; 5] = [
    1.0,
    -2.0,
    1.0,
    -1.99004745483398,
    0.99007225036621,
];

/// The clock the programme stream clock ticks in, and the modulus a
/// presentation timestamp wraps at.
const CLOCK_TICKS_PER_SECOND: i64 = 90000;
const CLOCK_MODULUS: i64 = 1i64 << 33;

/// One two-pole section of the weighting filter, in direct form one.
struct TwoPole {
    b0: f64,
    b1: f64,
    b2: f64,
    a1: f64,
    a2: f64,
    x1: f64,
    x2: f64,
    y1: f64,
    y2: f64,
}

impl TwoPole {
    fn new(coefficients: [f64; 5]) -> Self {
        Self {
            b0: coefficients[0],
            b1: coefficients[1],
            b2: coefficients[2],
            a1: coefficients[3],
            a2: coefficients[4],
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2
            - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The coefficients of the high shelf at one sample rate: the published analog
/// shelf, bilinear-transformed with the corner prewarped onto the digital
/// frequency.
fn shelf_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * SHELF_CUTOFF / sample_rate).tan();
    let level = 10f64.powf(SHELF_GAIN / 20.0);
    let root = level.sqrt();
    let share = tangent / SHELF_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        (level + root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - level) / scale,
        (level - root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The coefficients of the low-frequency removal at one sample rate. The
/// published filter holds a double zero at zero frequency, so the numerator is
/// held and only the poles come from the bilinear transform.
fn rumble_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (PI * RUMBLE_CUTOFF / sample_rate).tan();
    let share = tangent / RUMBLE_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        1.0,
        -2.0,
        1.0,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The weighting filter coefficients at one sample rate. The published pair is
/// held at forty-eight kHz; every other rate is derived from the published
/// constants.
fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    if sample_rate == 48000 {
        (PUBLISHED_SHELF, PUBLISHED_RUMBLE)
    } else {
        let rate = sample_rate as f64;
        (shelf_coefficients(rate), rumble_coefficients(rate))
    }
}

/// The K-weighting filter: the high shelf followed by the low-frequency
/// removal.
struct KWeighting {
    shelf: TwoPole,
    rumble: TwoPole,
}

impl KWeighting {
    fn new(sample_rate: u32) -> Self {
        let (shelf, rumble) = k_weighting_coefficients(sample_rate);
        Self {
            shelf: TwoPole::new(shelf),
            rumble: TwoPole::new(rumble),
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        self.rumble.process(self.shelf.process(x))
    }
}

/// The part one channel plays in a standard-layout measurement. Advanced
/// layouts must provide each rendered speaker's position under Annex 3 rather
/// than inferring weights from their channel count.
fn measurement_weights(channels: usize) -> R<Vec<f64>> {
    let weights = disc_library::audio_restoration::measurement_weights(channels);
    if weights.len() == channels {
        Ok(weights)
    } else {
        Err(format!(
            "ITU-R BS.1770-6 Annex 3 needs one speaker position for each of the {channels} channels"
        ))
    }
}

/// The part one channel plays in a measurement of the given layout.
fn measurement_weights_for(
    channels: usize,
    positions: Option<&[disc_library::audio_restoration::LoudnessChannelPosition]>,
) -> R<Vec<f64>> {
    disc_library::audio_restoration::measurement_weights_for(channels, positions)
}

/// The loudness a mean square reads, in loudness units.
fn loudness_of(mean_square: f64) -> f64 {
    LOUDNESS_OFFSET + 10.0 * mean_square.log10()
}

/// A peak in decibels relative to full scale.
fn decibels(peak: f64) -> f64 {
    20.0 * peak.log10()
}

/// One channel's contribution to a measurement.
struct ChannelTrace {
    /// The mean square of the weighted signal in every tenth of a second.
    windows: Vec<f64>,
    /// The largest sample of the channel.
    peak: f64,
    /// The largest oversampled peak of the channel.
    true_peak: f64,
}

/// What a measurement of one soundtrack found.
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessReport {
    /// The gated integrated loudness of the programme, in loudness units.
    /// None when no block passes the gates, as in a silent programme.
    pub integrated: Option<f64>,
    /// The largest four-tenths-of-a-second loudness seen, in loudness units.
    pub max_momentary: Option<f64>,
    /// The largest three-second loudness seen, in loudness units.
    pub max_short_term: Option<f64>,
    /// The largest oversampled peak, in decibels relative to full scale.
    pub true_peak: f64,
    /// The largest sample peak, in decibels relative to full scale.
    pub sample_peak: f64,
    /// How long the programme is, in seconds.
    pub seconds: f64,
    /// How many tenth-of-a-second measurement blocks the programme holds.
    pub blocks: usize,
    /// How many four-tenths-of-a-second gate blocks survive both gates.
    pub gated_blocks: usize,
}

/// Measure one soundtrack.
///
/// The channels are measured at the same time on separate cores and the
/// results are put back together in order, so the answer does not depend on
/// how many cores the machine has.
pub fn measure_soundtrack(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
) -> R<LoudnessReport> {
    measure_soundtrack_for(samples, channels, sample_rate, None)
}

/// Measure one soundtrack whose layout is described by explicit speaker
/// positions, for a programme no standard channel order covers.
pub fn measure_soundtrack_for(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
    positions: Option<&[disc_library::audio_restoration::LoudnessChannelPosition]>,
) -> R<LoudnessReport> {
    if channels == 0 {
        return Err("a soundtrack needs at least one channel".to_string());
    }
    if sample_rate < 8000 {
        return Err(format!(
            "a sample rate of {sample_rate} hertz is too low to measure"
        ));
    }
    if samples.is_empty() {
        return Err("the soundtrack is empty".to_string());
    }
    if samples.len() % channels != 0 {
        return Err(format!(
            "{} samples do not form whole frames of {channels} channels",
            samples.len()
        ));
    }
    let weights = measurement_weights_for(channels, positions)?;
    let indices: Vec<usize> = (0..channels).collect();
    let phases = interpolation_phases();
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let (traces, _) = parallel_map(&topology, "audio-loudness-measure", &indices, |&index| {
        measure_channel(samples, channels, index, sample_rate, &phases)
    });
    let frames = samples.len() / channels;
    Ok(combine_traces(&traces, &weights, frames, sample_rate))
}

/// Measure one channel of an interleaved soundtrack.
fn measure_channel(
    samples: &[f64],
    channels: usize,
    index: usize,
    sample_rate: u32,
    phases: &[[f64; OVERSAMPLE_WIDTH]; OVERSAMPLE_PHASES],
) -> ChannelTrace {
    let frames = samples.len() / channels;
    let block_len = (sample_rate as usize / 10).max(1);
    let mut weighting = KWeighting::new(sample_rate);
    let mut windows: Vec<f64> = Vec::new();
    let mut peak = 0.0f64;
    let mut sum = 0.0f64;
    let mut count = 0usize;
    for frame in 0..frames {
        let value = samples[frame * channels + index];
        let magnitude = value.abs();
        if magnitude > peak {
            peak = magnitude;
        }
        let weighted = weighting.process(value);
        sum += weighted * weighted;
        count += 1;
        if count == block_len {
            windows.push(sum / count as f64);
            sum = 0.0;
            count = 0;
        }
    }
    let channel: Vec<f64> = (0..frames).map(|f| samples[f * channels + index]).collect();
    let true_peaks = true_peaks(&channel, phases);
    let true_peak = true_peaks.iter().copied().fold(0.0f64, f64::max);
    ChannelTrace {
        windows,
        peak,
        true_peak,
    }
}

/// Put the per-channel traces back together into one report.
fn combine_traces(
    traces: &[ChannelTrace],
    weights: &[f64],
    frames: usize,
    sample_rate: u32,
) -> LoudnessReport {
    let blocks = traces.iter().map(|trace| trace.windows.len()).max().unwrap_or(0);
    let mut combined: Vec<f64> = vec![0.0; blocks];
    for (trace, &weight) in traces.iter().zip(weights.iter()) {
        for (block, &mean_square) in trace.windows.iter().enumerate() {
            if block < blocks {
                combined[block] += weight * mean_square;
            }
        }
    }
    let sample_peak = traces.iter().map(|trace| trace.peak).fold(0.0f64, f64::max);
    let true_peak = traces
        .iter()
        .map(|trace| trace.true_peak)
        .fold(0.0f64, f64::max);
    let max_momentary = sliding_loudness_max(&combined, 4);
    let max_short_term = sliding_loudness_max(&combined, 30);
    let groups = group_blocks(&combined, 4);
    let (integrated, gated_blocks) = gated_integrated(&groups);
    let seconds = frames as f64 / sample_rate as f64;
    LoudnessReport {
        integrated,
        max_momentary,
        max_short_term,
        true_peak: decibels(true_peak),
        sample_peak: decibels(sample_peak),
        seconds,
        blocks,
        gated_blocks,
    }
}

/// The largest loudness of any forward window of the given block count.
fn sliding_loudness_max(combined: &[f64], window: usize) -> Option<f64> {
    if window == 0 || combined.len() < window {
        return None;
    }
    let mut best = f64::NEG_INFINITY;
    for start in 0..=(combined.len() - window) {
        let mean = combined[start..start + window].iter().sum::<f64>() / window as f64;
        let loud = loudness_of(mean);
        if loud > best {
            best = loud;
        }
    }
    Some(best)
}

/// Group the tenth-of-a-second blocks into ITU-R BS.1770-4 400 ms gating
/// blocks with 75% overlap (100 ms hop), dropping incomplete trailing blocks.
fn group_blocks(combined: &[f64], group: usize) -> Vec<f64> {
    if group == 0 || combined.len() < group {
        return Vec::new();
    }
    let mut groups = Vec::with_capacity(combined.len() - group + 1);
    let mut running: f64 = combined[..group].iter().sum();
    groups.push(running / group as f64);
    for end in group..combined.len() {
        running += combined[end] - combined[end - group];
        groups.push((running / group as f64).max(0.0));
    }
    groups
}

/// The two-stage gate of the integrated loudness.
///
/// The absolute gate drops every block below the published floor. The
/// relative gate sits ten loudness units below the average of the survivors,
/// and every block below it is dropped too. What survives is averaged.
fn gated_integrated(groups: &[f64]) -> (Option<f64>, usize) {
    let passing: Vec<f64> = groups
        .iter()
        .copied()
        .filter(|&mean_square| loudness_of(mean_square) >= ABSOLUTE_GATE)
        .collect();
    if passing.is_empty() {
        return (None, 0);
    }
    let mean = passing.iter().sum::<f64>() / passing.len() as f64;
    let gate = loudness_of(mean) - RELATIVE_GATE_STEP;
    let kept: Vec<f64> = passing
        .into_iter()
        .filter(|&mean_square| loudness_of(mean_square) >= gate)
        .collect();
    if kept.is_empty() {
        return (None, 0);
    }
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    (Some(loudness_of(mean)), kept.len())
}

/// The local true-peak at every position of one channel.
fn true_peaks(channel: &[f64], phases: &[[f64; OVERSAMPLE_WIDTH]; OVERSAMPLE_PHASES]) -> Vec<f64> {
    let n = channel.len();
    let mut out = vec![0.0f64; n];
    for (position, slot) in out.iter_mut().enumerate() {
        let mut peak = channel[position].abs();
        for phase in phases.iter() {
            let mut sum = 0.0f64;
            for (index, &tap) in phase.iter().enumerate() {
                let source = position as isize + index as isize - OVERSAMPLE_HALF as isize;
                if source >= 0 && (source as usize) < n {
                    sum += tap * channel[source as usize];
                }
            }
            let magnitude = sum.abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
        *slot = peak;
    }
    out
}

/// The coefficient of a one-pole smoother that settles in the given time.
fn one_pole(time_ms: f64, rate: f64) -> f64 {
    1.0 - (-1.0 / (time_ms * rate / 1000.0)).exp()
}

/// The settings of the true-peak limiter.
#[derive(Debug, Clone)]
pub struct LimiterSettings {
    /// How fast the gain closes on a peak, in milliseconds.
    pub attack_ms: f64,
    /// How fast the gain opens again after a peak, in milliseconds.
    pub release_ms: f64,
    /// How far ahead of the output the detector looks, in milliseconds. The
    /// gain has this long to close before the peak it is chasing arrives.
    pub lookahead_ms: f64,
}

impl Default for LimiterSettings {
    fn default() -> Self {
        Self {
            attack_ms: 1.0,
            release_ms: 60.0,
            lookahead_ms: 5.0,
        }
    }
}

/// Compute one multichannel-linked look-ahead gain curve from the per-frame
/// maximum oversampled peak across all channels.
fn compute_linked_gains(
    linked_peaks: &[f64],
    guard_ceiling: f64,
    lookahead: usize,
    attack: f64,
    release: f64,
) -> Vec<f64> {
    let frames = linked_peaks.len();
    if frames == 0 {
        return Vec::new();
    }
    let envelope = window_peak(linked_peaks, OVERSAMPLE_HALF, lookahead);
    let sinc_env = window_peak(linked_peaks, OVERSAMPLE_HALF, OVERSAMPLE_HALF);
    let mut applied = if envelope[0] > guard_ceiling {
        guard_ceiling / envelope[0]
    } else {
        1.0
    };
    let mut gains = Vec::with_capacity(frames);
    for position in 0..frames {
        let future = envelope[position];
        let target = if future > guard_ceiling {
            guard_ceiling / future
        } else {
            1.0
        };
        let coefficient = if target < applied { attack } else { release };
        applied += coefficient * (target - applied);
        let local = sinc_env[position];
        if local > guard_ceiling {
            applied = applied.min(guard_ceiling / local);
        }
        gains.push(applied);
    }
    gains
}

/// Hold a true-peak ceiling on one interleaved soundtrack using a multichannel-
/// linked look-ahead envelope so stereo/surround image balance is preserved at
/// every sample.
pub fn limit_to_ceiling(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
    ceiling_db: f64,
    settings: &LimiterSettings,
) -> R<Vec<f64>> {
    validate_soundtrack(samples, channels, sample_rate)?;
    let frames = samples.len() / channels;
    if frames == 0 {
        return Ok(Vec::new());
    }
    let ceiling = 10f64.powf(ceiling_db / 20.0);
    let guard_ceiling = ceiling * LIMITER_GUARD;
    let indices: Vec<usize> = (0..channels).collect();
    let phases = interpolation_phases();
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());

    // Deinterleave and measure 8x oversampled peak envelopes in parallel per channel.
    let (ch_and_peaks, _) = parallel_map(
        &topology,
        "audio-true-peak-detect",
        &indices,
        |&index| {
            let channel: Vec<f64> = (0..frames).map(|f| samples[f * channels + index]).collect();
            let peaks = true_peaks(&channel, &phases);
            (channel, peaks)
        },
    );

    let mut linked_peaks = vec![0.0f64; frames];
    let mut max_peak = 0.0f64;
    for (_, peaks) in &ch_and_peaks {
        for (dst, &p) in linked_peaks.iter_mut().zip(peaks.iter()) {
            if p > *dst {
                *dst = p;
            }
            if p > max_peak {
                max_peak = p;
            }
        }
    }
    if max_peak <= guard_ceiling {
        return Ok(samples.to_vec());
    }

    let rate = sample_rate as f64;
    let clamped_la_ms = settings.lookahead_ms.clamp(0.0, 1000.0);
    let lookahead = ((rate * clamped_la_ms / 1000.0).round() as usize).max(OVERSAMPLE_HALF);
    let attack = one_pole(settings.attack_ms.clamp(1e-4, 10_000.0), rate);
    let release = one_pole(settings.release_ms.clamp(1e-4, 60_000.0), rate);

    let gains1 = compute_linked_gains(&linked_peaks, guard_ceiling, lookahead, attack, release);
    let raw_channels: Vec<Vec<f64>> = ch_and_peaks.into_iter().map(|(c, _)| c).collect();

    // Pass 1: apply identical linked gain across all channels and measure post peaks.
    let (pass1, _) = parallel_map(
        &topology,
        "audio-true-peak-limit",
        &indices,
        |&index| {
            let out: Vec<f64> = raw_channels[index]
                .iter()
                .zip(gains1.iter())
                .map(|(&v, &g)| v * g)
                .collect();
            let peaks = true_peaks(&out, &phases);
            (out, peaks)
        },
    );

    let mut post_linked = vec![0.0f64; frames];
    let mut post_max = 0.0f64;
    for (_, peaks) in &pass1 {
        for (dst, &p) in post_linked.iter_mut().zip(peaks.iter()) {
            if p > *dst {
                *dst = p;
            }
            if p > post_max {
                post_max = p;
            }
        }
    }

    let mut final_channels: Vec<Vec<f64>> = pass1.into_iter().map(|(c, _)| c).collect();

    // Pass 2: localized linked envelope for any transient FM sideband overshoot,
    // avoiding global attenuation of the entire programme.
    if post_max > ceiling * 0.995 {
        let gains2 =
            compute_linked_gains(&post_linked, guard_ceiling, lookahead, attack, release);
        let (pass2, _) = parallel_map(
            &topology,
            "audio-true-peak-refine",
            &indices,
            |&index| {
                let out: Vec<f64> = final_channels[index]
                    .iter()
                    .zip(gains2.iter())
                    .map(|(&v, &g)| v * g)
                    .collect();
                let pk = true_peaks(&out, &phases)
                    .iter()
                    .copied()
                    .fold(0.0f64, f64::max);
                (out, pk)
            },
        );
        post_max = pass2.iter().map(|(_, pk)| *pk).fold(0.0f64, f64::max);
        final_channels = pass2.into_iter().map(|(c, _)| c).collect();
    }

    // Final shared safety trim preserves exact multichannel balance.
    if post_max > ceiling * 0.998 {
        let trim = (ceiling * 0.995) / post_max;
        for channel in &mut final_channels {
            for value in channel.iter_mut() {
                *value *= trim;
            }
        }
    }
    Ok(interleave(final_channels, channels))
}

/// The largest value in each sliding window `[pos - behind ..= pos + ahead]`.
fn window_peak(values: &[f64], behind: usize, ahead: usize) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![0.0f64; n];
    if n == 0 {
        return out;
    }
    let mut deque: VecDeque<usize> = VecDeque::new();
    let mut filled = 0usize;
    for position in 0..n {
        let limit = (position + ahead).min(n - 1);
        while filled <= limit {
            while let Some(&back) = deque.back() {
                if values[back] <= values[filled] {
                    deque.pop_back();
                } else {
                    break;
                }
            }
            deque.push_back(filled);
            filled += 1;
        }
        let min_keep = position.saturating_sub(behind);
        while let Some(&front) = deque.front() {
            if front < min_keep {
                deque.pop_front();
            } else {
                break;
            }
        }
        if let Some(&front) = deque.front() {
            out[position] = values[front];
        }
    }
    out
}

/// The settings of the dialogue compressor.
#[derive(Debug, Clone)]
pub struct CompressionSettings {
    /// The level the compression starts to bite, in decibels full scale.
    pub threshold_db: f64,
    /// How hard a level above the threshold is pushed down.
    pub ratio: f64,
    /// The width of the soft knee, in decibels, centred on the threshold.
    pub knee_db: f64,
    /// How fast the detector closes on a loud syllable, in milliseconds.
    pub attack_ms: f64,
    /// How fast the detector opens again, in milliseconds.
    pub release_ms: f64,
    /// The make-up gain applied after the compression, in decibels.
    pub makeup_db: f64,
}

impl CompressionSettings {
    /// Gentle settings for legacy tape and disc dialogue: a low ratio and a
    /// wide soft knee lift the quiet syllables toward the loud ones without
    /// squashing the programme.
    pub fn legacy_dialogue() -> Self {
        Self {
            threshold_db: -18.0,
            ratio: 2.0,
            knee_db: 12.0,
            attack_ms: 20.0,
            release_ms: 250.0,
            makeup_db: 0.0,
        }
    }
}

/// The gain the compressor asks for at one detector level, in decibels.
///
/// Below the knee the gain is unity. Above the knee a level is pushed down by
/// the ratio. Inside the knee a quadratic bridges the two, so the gain and its
/// slope are continuous at both edges of the knee.
fn compression_gain_db(level_db: f64, settings: &CompressionSettings) -> f64 {
    let ratio = settings.ratio.max(1.0);
    let slope = 1.0 / ratio - 1.0;
    let threshold = settings.threshold_db;
    let knee = settings.knee_db.max(0.0);
    if knee <= f64::EPSILON {
        return if level_db <= threshold {
            0.0
        } else {
            slope * (level_db - threshold)
        };
    }
    let lower = threshold - knee / 2.0;
    let upper = threshold + knee / 2.0;
    if level_db <= lower {
        0.0
    } else if level_db >= upper {
        slope * (level_db - threshold)
    } else {
        let x = level_db - lower;
        slope * x * x / (2.0 * knee)
    }
}

/// Apply the dialogue compressor to one interleaved soundtrack using a
/// multichannel-linked envelope detector so stereo/surround balance is
/// preserved across every frame.
pub fn compress(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
    settings: &CompressionSettings,
) -> R<Vec<f64>> {
    validate_soundtrack(samples, channels, sample_rate)?;
    let frames = samples.len() / channels;
    let rate = sample_rate as f64;
    let attack = one_pole(settings.attack_ms.max(f64::EPSILON), rate);
    let release = one_pole(settings.release_ms.max(f64::EPSILON), rate);
    let makeup = 10f64.powf(settings.makeup_db / 20.0);

    let mut envelope = 0.0f64;
    let mut gains = Vec::with_capacity(frames);
    for frame in 0..frames {
        let mut magnitude = 0.0f64;
        let base = frame * channels;
        for ch in 0..channels {
            let v = samples[base + ch].abs();
            if v > magnitude {
                magnitude = v;
            }
        }
        let coefficient = if magnitude > envelope { attack } else { release };
        envelope += coefficient * (magnitude - envelope);
        let level_db = if envelope > 0.0 {
            20.0 * envelope.log10()
        } else {
            f64::NEG_INFINITY
        };
        gains.push(10f64.powf(compression_gain_db(level_db, settings) / 20.0) * makeup);
    }

    let indices: Vec<usize> = (0..channels).collect();
    let topology = crate::media_pipeline::active_topology(crate::overrides::accelerators_enabled());
    let (compressed, _) = parallel_map(
        &topology,
        "audio-dialogue-compress",
        &indices,
        |&index| {
            (0..frames)
                .map(|frame| samples[frame * channels + index] * gains[frame])
                .collect::<Vec<f64>>()
        },
    );
    Ok(interleave(compressed, channels))
}

/// One observed alignment between the sound and picture clocks.
///
/// Dormant: the typed anchor belongs to the playback retiming stage that
/// will observe a stream of clocks; the tracker takes raw timestamps until
/// then.
#[allow(dead_code)]
#[derive(Debug, Clone, Copy)]
pub struct DriftAnchor {
    /// The sound presentation clock, in programme-stream ticks.
    pub audio_ticks: i64,
    /// The picture presentation clock, in programme-stream ticks.
    pub picture_ticks: i64,
}

/// The drift between two clocks, estimated from anchors.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftEstimate {
    /// The sound clock offset at the first anchor, in ticks.
    pub offset_ticks: f64,
    /// How fast the sound clock drifts against the picture clock, in ticks
    /// per second.
    pub rate: f64,
    /// How many anchors the estimate rests on.
    pub anchors: usize,
}

/// The correction a drift estimate asks for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct DriftCorrection {
    /// Ticks to take off the sound clock to align it at the first anchor.
    pub offset_ticks: i64,
    /// The factor the sound samples are resampled by so the sound keeps pace
    /// with the picture for the whole programme.
    pub resample_ratio: f64,
}

/// Streaming drift estimation over presentation timestamps.
///
/// Each anchor is unwrapped against the previous one on its own stream, so a
/// timestamp that wraps at the modulus of the programme-stream clock is read
/// correctly. The offset is the median of the observed offsets and the rate is
/// the median of the pairwise slopes, so a single bad anchor cannot move the
/// answer much.
#[derive(Default)]
pub struct DriftTracker {
    last_audio: Option<i64>,
    last_picture: Option<i64>,
    first_picture: Option<i64>,
    anchors: Vec<(f64, f64)>,
}

impl DriftTracker {
    pub fn new() -> Self {
        Self::default()
    }

    /// Record one alignment between the sound and picture clocks.
    pub fn observe(&mut self, audio_ticks: i64, picture_ticks: i64) {
        let audio = unwrap_ticks(audio_ticks, self.last_audio);
        let picture = unwrap_ticks(picture_ticks, self.last_picture);
        self.last_audio = Some(audio);
        self.last_picture = Some(picture);
        if self.first_picture.is_none() {
            self.first_picture = Some(picture);
        }
        let base = self.first_picture.unwrap_or(picture);
        let seconds = (picture - base) as f64 / CLOCK_TICKS_PER_SECOND as f64;
        let offset = (audio - picture) as f64;
        self.anchors.push((seconds, offset));
    }

    /// The drift the observed anchors describe.
    pub fn estimate(&self) -> R<DriftEstimate> {
        if self.anchors.is_empty() {
            return Err("no drift anchors were observed".to_string());
        }
        if self.anchors.len() == 1 {
            let (_, offset) = self.anchors[0];
            return Ok(DriftEstimate {
                offset_ticks: offset,
                rate: 0.0,
                anchors: 1,
            });
        }
        let count = self.anchors.len();
        let mut slopes: Vec<f64> = Vec::with_capacity(count * (count - 1) / 2);
        for i in 0..count {
            for j in (i + 1)..count {
                let (t0, o0) = self.anchors[i];
                let (t1, o1) = self.anchors[j];
                if t1 != t0 {
                    slopes.push((o1 - o0) / (t1 - t0));
                }
            }
        }
        let rate = median(&mut slopes).unwrap_or(0.0);
        let residuals: Vec<f64> = self
            .anchors
            .iter()
            .map(|&(seconds, offset)| offset - rate * seconds)
            .collect();
        let offset = median(&mut residuals.clone()).unwrap_or(0.0);
        Ok(DriftEstimate {
            offset_ticks: offset,
            rate,
            anchors: count,
        })
    }

    /// The correction the observed drift asks for.
    pub fn correct(&self, _sample_rate: u32) -> R<DriftCorrection> {
        let estimate = self.estimate()?;
        let ratio = 1.0 - estimate.rate / CLOCK_TICKS_PER_SECOND as f64;
        Ok(DriftCorrection {
            offset_ticks: estimate.offset_ticks.round() as i64,
            resample_ratio: ratio,
        })
    }
}

/// Bring a wrapped timestamp back next to the previous one on the same stream.
fn unwrap_ticks(value: i64, last: Option<i64>) -> i64 {
    match last {
        None => value,
        Some(previous) => {
            let difference = value - previous;
            let half = CLOCK_MODULUS / 2;
            if difference > half {
                value - CLOCK_MODULUS
            } else if difference < -half {
                value + CLOCK_MODULUS
            } else {
                value
            }
        }
    }
}

/// Programme-stream ticks to seconds.
///
/// Dormant: the conversion belongs to the playback retiming stage; the
/// chapter cut keeps its arithmetic on the clock's own ticks.
#[allow(dead_code)]
pub fn ticks_to_seconds(ticks: i64) -> f64 {
    ticks as f64 / CLOCK_TICKS_PER_SECOND as f64
}

/// Seconds to programme-stream ticks.
///
/// Dormant: the conversion belongs to the playback retiming stage.
#[allow(dead_code)]
pub fn seconds_to_ticks(seconds: f64) -> i64 {
    (seconds * CLOCK_TICKS_PER_SECOND as f64).round() as i64
}

/// The middle value of a sorted-aside collection.
fn median(values: &mut Vec<f64>) -> Option<f64> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(|a, b| a.total_cmp(b));
    let middle = values.len() / 2;
    if values.len() % 2 == 1 {
        Some(values[middle])
    } else {
        Some((values[middle - 1] + values[middle]) / 2.0)
    }
}

/// Resample one channel by the given ratio.
///
/// The output reads the input at a stride of the ratio, so a ratio below one
/// stretches the sound and a ratio above one compresses it. Linear
/// interpolation is enough for the small ratios a clock drift produces, and it
/// holds a steady signal and a steady slope exactly.
///
/// Dormant: the resampler belongs to the playback retiming stage that will
/// apply the drift correction's ratio; the chapter cut copies its frames
/// without resampling.
#[allow(dead_code)]
pub fn resample(samples: &[f64], ratio: f64) -> Vec<f64> {
    if samples.is_empty() || ratio <= 0.0 {
        return Vec::new();
    }
    let last = (samples.len() as f64 - 1.0) / ratio;
    let length = (last.floor() as usize) + 1;
    let mut out = Vec::with_capacity(length);
    for position in 0..length {
        let source = position as f64 * ratio;
        out.push(linear_sample(samples, source));
    }
    out
}

/// One linear interpolation of a signal at a fractional position.
///
/// Dormant with the resampler it serves.
#[allow(dead_code)]
fn linear_sample(samples: &[f64], position: f64) -> f64 {
    let n = samples.len();
    if n == 0 {
        return 0.0;
    }
    if position <= 0.0 {
        return samples[0];
    }
    if position >= (n - 1) as f64 {
        return samples[n - 1];
    }
    let left = position.floor() as usize;
    let right = (left + 1).min(n - 1);
    let share = position - left as f64;
    samples[left] * (1.0 - share) + samples[right] * share
}

/// The settings of one normalisation run.
#[derive(Debug, Clone)]
pub struct NormalizationSettings {
    /// The integrated loudness the soundtrack is brought to, in loudness
    /// units.
    pub target_lufs: f64,
    /// The true-peak ceiling the output is held under, in decibels relative to
    /// full scale.
    pub ceiling_db: f64,
    /// The dialogue compressor to apply, if any. Its make-up gain becomes the
    /// normalisation gain.
    pub dialogue: Option<CompressionSettings>,
    /// The rendered position of every channel of the programme, for a layout
    /// no standard channel order covers. Left empty, the published weights of
    /// the channel count are used.
    pub channel_positions: Vec<disc_library::audio_restoration::LoudnessChannelPosition>,
}

/// What a normalisation run reports.
#[derive(Debug, Clone, PartialEq)]
pub struct NormalizationReport {
    /// The integrated loudness measured before, in loudness units.
    pub measured_lufs: Option<f64>,
    /// The loudness the run aimed at.
    pub target_lufs: f64,
    /// The gain the run applied, in decibels.
    pub applied_gain_db: f64,
    /// The true-peak before, in decibels relative to full scale.
    pub true_peak_before: f64,
    /// The true-peak after, in decibels relative to full scale.
    pub true_peak_after: f64,
    /// Whether the dialogue compressor engaged.
    pub compressed: bool,
}

/// Bring one soundtrack to a target loudness, with gentle dialogue
/// compression and a true-peak ceiling.
///
/// The soundtrack is measured, the gain that reaches the target is worked out,
/// the compressor (when one is set) applies it as make-up gain, and the output
/// is held under the ceiling. The report says what was measured before and
/// after.
pub fn normalize_soundtrack(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
    settings: &NormalizationSettings,
) -> R<(Vec<f64>, NormalizationReport)> {
    let positions = if settings.channel_positions.is_empty() {
        None
    } else {
        Some(settings.channel_positions.as_slice())
    };
    let before = measure_soundtrack_for(samples, channels, sample_rate, positions)?;
    let gain_db = match before.integrated {
        Some(loudness) => settings.target_lufs - loudness,
        None => 0.0,
    };
    let (worked, total_gain_db) = match &settings.dialogue {
        Some(dialogue) => {
            let mut compression = dialogue.clone();
            compression.makeup_db = gain_db;
            let compressed = compress(samples, channels, sample_rate, &compression)?;
            // The make-up gain was measured against the uncompressed
            // programme; dynamic material loses crest factor to the
            // compressor, so re-measure and apply the residual to land on the
            // target instead of a few LU below it.
            let residual_db =
                match measure_soundtrack_for(&compressed, channels, sample_rate, positions)?
                    .integrated
                {
                    Some(loudness) => settings.target_lufs - loudness,
                    None => 0.0,
                };
            let residual = 10f64.powf(residual_db / 20.0);
            (
                compressed
                    .iter()
                    .map(|&value| value * residual)
                    .collect::<Vec<f64>>(),
                gain_db + residual_db,
            )
        }
        None => {
            let linear = 10f64.powf(gain_db / 20.0);
            (
                samples.iter().map(|&value| value * linear).collect(),
                gain_db,
            )
        }
    };
    let limited = limit_to_ceiling(
        &worked,
        channels,
        sample_rate,
        settings.ceiling_db,
        &LimiterSettings::default(),
    )?;
    let after = measure_soundtrack_for(&limited, channels, sample_rate, positions)?;
    let report = NormalizationReport {
        measured_lufs: before.integrated,
        target_lufs: settings.target_lufs,
        applied_gain_db: total_gain_db,
        true_peak_before: before.true_peak,
        true_peak_after: after.true_peak,
        compressed: settings.dialogue.is_some(),
    };
    Ok((limited, report))
}

/// Decode a sixteen-bit little-endian soundtrack to unit-range samples.
pub fn from_pcm16(bytes: &[u8]) -> R<Vec<f64>> {
    if bytes.len() % 2 != 0 {
        return Err(format!(
            "{} bytes do not form whole sixteen-bit samples",
            bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for pair in bytes.chunks_exact(2) {
        let raw = u16::from_le_bytes([pair[0], pair[1]]) as i16;
        out.push(f64::from(raw) / 32768.0);
    }
    Ok(out)
}

/// Encode unit-range samples back to sixteen-bit little-endian bytes.
pub fn to_pcm16(samples: &[f64]) -> Vec<u8> {
    let mut out = Vec::with_capacity(samples.len() * 2);
    for &value in samples {
        let clamped = value.clamp(-1.0, 1.0);
        let raw = (clamped * 32768.0).round().clamp(-32768.0, 32767.0) as i16;
        out.extend_from_slice(&raw.to_le_bytes());
    }
    out
}

/// Check the shape of an interleaved soundtrack.
fn validate_soundtrack(samples: &[f64], channels: usize, sample_rate: u32) -> R<()> {
    if channels == 0 {
        return Err("a soundtrack needs at least one channel".to_string());
    }
    if sample_rate < 8000 {
        return Err(format!(
            "a sample rate of {sample_rate} hertz is too low"
        ));
    }
    if samples.is_empty() {
        return Err("the soundtrack is empty".to_string());
    }
    if samples.len() % channels != 0 {
        return Err(format!(
            "{} samples do not form whole frames of {channels} channels",
            samples.len()
        ));
    }
    Ok(())
}

/// Put per-channel results back into one interleaved soundtrack.
fn interleave(channels: Vec<Vec<f64>>, count: usize) -> Vec<f64> {
    let frames = channels.first().map_or(0, Vec::len);
    let mut out = vec![0.0f64; frames * count];
    for (channel, values) in channels.into_iter().enumerate() {
        for (frame, value) in values.into_iter().enumerate() {
            out[frame * count + channel] = value;
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Live capture loudness filter (capture-live-loudness)
// ---------------------------------------------------------------------------

/// One momentary loudness window, in milliseconds (EBU Tech 3341 §2.2 and
/// ITU-R BS.1770-6 Annex 1 specify a 400 ms rectangular window).
const LIVE_MOMENTARY_WINDOW_MS: f64 = 400.0;

/// Fixed-length sliding window sum using two stacks. Every frame energy is
/// added at most twice and never subtracted, preventing floating-point
/// cancellation drift when loud audio is followed by digital silence.
struct SlidingSum {
    capacity: usize,
    front: Vec<f64>,
    back: Vec<f64>,
    back_sum: f64,
}

impl SlidingSum {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            front: Vec::with_capacity(capacity),
            back: Vec::with_capacity(capacity),
            back_sum: 0.0,
        }
    }

    fn len(&self) -> usize {
        self.front.len() + self.back.len()
    }

    fn is_full(&self) -> bool {
        self.len() == self.capacity
    }

    fn sum(&self) -> f64 {
        self.front.last().copied().unwrap_or(0.0) + self.back_sum
    }

    fn push(&mut self, value: f64) {
        if self.len() == self.capacity {
            if self.front.is_empty() {
                let mut acc = 0.0;
                while let Some(v) = self.back.pop() {
                    acc += v;
                    self.front.push(acc);
                }
                self.back_sum = 0.0;
            }
            self.front.pop();
        }
        self.back.push(value);
        self.back_sum += value;
    }
}

/// Fixed-length sliding window maximum using two stacks. Peak magnitudes are
/// nonnegative, so an empty half contributes zero.
struct SlidingMax {
    capacity: usize,
    front: Vec<f64>,
    back: Vec<f64>,
    back_max: f64,
}

impl SlidingMax {
    fn new(capacity: usize) -> Self {
        Self {
            capacity,
            front: Vec::with_capacity(capacity),
            back: Vec::with_capacity(capacity),
            back_max: 0.0,
        }
    }

    fn max(&self) -> f64 {
        self.front.last().copied().unwrap_or(0.0).max(self.back_max)
    }

    fn push(&mut self, value: f64) {
        if self.front.len() + self.back.len() == self.capacity {
            if self.front.is_empty() {
                let mut acc = 0.0f64;
                while let Some(v) = self.back.pop() {
                    acc = acc.max(v);
                    self.front.push(acc);
                }
                self.back_max = 0.0;
            }
            self.front.pop();
        }
        self.back.push(value);
        self.back_max = self.back_max.max(value);
    }
}

/// The render metadata a caller supplies for object-based audio that has
/// already been rendered to PCM.
pub type LiveLoudnessRenderContext = disc_library::audio_restoration::LoudnessRenderContext;

/// The knobs one live loudness filter carries. Every field is a runtime
/// setting reached through the CLI, the RPC surface, and the Settings tab;
/// nothing here is fixed at build time.
#[derive(Clone, Debug)]
pub struct LiveLoudnessSettings {
    /// The loudness the programme is brought to, in LUFS.
    pub target_lufs: f64,
    /// The true-peak ceiling the output is held under, in dBTP.
    pub ceiling_dbtp: f64,
    /// The gain response time constant, in milliseconds. A smaller value
    /// tracks the programme faster; a larger value moves more gently.
    pub response_ms: f64,
    /// When true the audio passes through untouched; the meters keep reading.
    pub bypass: bool,
    /// A position for each channel when the rendered programme uses an
    /// advanced speaker configuration. Positions follow the interleaved PCM
    /// channel order. Omitting them is valid for standard layouts through
    /// eight channels and refused for larger layouts.
    pub channel_positions: Option<Vec<disc_library::audio_restoration::LoudnessChannelPosition>>,
    /// Descriptive render context for object-based PCM that has already been
    /// rendered upstream. This filter measures the rendered channels; it does
    /// not claim to render object signals itself.
    pub render_context: Option<LiveLoudnessRenderContext>,
}

impl Default for LiveLoudnessSettings {
    fn default() -> Self {
        Self {
            target_lufs: -23.0,
            ceiling_dbtp: -1.0,
            response_ms: LIVE_MOMENTARY_WINDOW_MS,
            bypass: false,
            channel_positions: None,
            render_context: None,
        }
    }
}

/// The input and output momentary loudness readings over the latest sliding
/// 400 ms window (EBU Tech 3341 §2.2). Momentary loudness is ungated; `None`
/// means fewer than 400 ms have arrived or the window is digital silence
/// (zero energy, which has no finite logarithm).
#[derive(Clone, Debug, Default, PartialEq, serde::Serialize)]
pub struct LiveLoudnessReading {
    pub target_lufs: f64,
    pub bypass: bool,
    /// The ungated sliding 400 ms momentary loudness of the input, in LUFS.
    pub input_lufs: Option<f64>,
    /// The ungated sliding 400 ms momentary loudness of the output, in LUFS.
    pub output_lufs: Option<f64>,
    /// The oversampled true peak of the latest 400 ms input window, in dBTP.
    pub input_peak_dbtp: Option<f64>,
    /// The oversampled true peak of the latest 400 ms output window, in dBTP.
    pub output_peak_dbtp: Option<f64>,
    /// The object-audio render context supplied for the measured PCM, when
    /// the programme was rendered from object-based audio.
    pub render_context: Option<LiveLoudnessRenderContext>,
}

/// A streaming loudness normalizer and momentary meter for live captured audio.
///
/// The live sibling of [`NormalizationSettings`]: it uses the same K-weighting
/// and true-peak ceiling, reports ungated sliding 400 ms momentary loudness per
/// EBU Tech 3341 §2.2, and applies the BS.1770-6 Annex 1 −70 LUFS absolute gate
/// only to gain targeting so digital silence or sub-gate noise holds the last
/// gain rather than chasing a level that is not there. It never adds, drops, or
/// resamples a sample, so the picture and the sound stay in step; it keeps the
/// channel layout it is handed; and partial PCM frames are refused with a
/// scoped error before mutating state.
///
/// The samples live in the filter chain's domain: interleaved `f64` values at
/// the i16 scale (plus or minus 32768), the same domain the per-source filter
/// chain works in. [`LiveLoudnessNormalizer::process`] rewrites the buffer in
/// place and returns the latest sliding 400 ms readings for the input and
/// output meters.
pub struct LiveLoudnessNormalizer {
    settings: LiveLoudnessSettings,
    sample_rate: u32,
    channels: usize,
    /// K-weighting state, input pass and output pass, one filter per channel.
    kw_in: Vec<KWeighting>,
    kw_out: Vec<KWeighting>,
    /// Per-channel measurement weights (ITU-R BS.1770-6 Annexes 1 and 3).
    weights: Vec<f64>,
    /// The length of one sliding momentary window, in frames.
    window_frames: usize,
    /// Sliding 400 ms weighted mean-square windows of the input and output passes.
    in_sq_window: SlidingSum,
    out_sq_window: SlidingSum,
    /// Sliding 400 ms oversampled true-peak windows of the input and output passes.
    in_peak_window: SlidingMax,
    out_peak_window: SlidingMax,
    /// Reusable per-chunk scratch for per-frame peak magnitudes.
    frame_in_peaks: Vec<f64>,
    frame_out_peaks: Vec<f64>,
    // Each pass retains the FIR footprint across capture callbacks.
    prev_in: Vec<Vec<f64>>,
    prev_out: Vec<Vec<f64>>,
    phases: [[f64; OVERSAMPLE_WIDTH]; OVERSAMPLE_PHASES],
    /// The smoothed gain the filter applies, and the target it moves toward.
    gain: f64,
    target_gain: f64,
    last_reading: LiveLoudnessReading,
}

impl LiveLoudnessNormalizer {
    /// A normalizer for one live source. `channels` and `sample_rate` pin the
    /// filter's state; a later call carrying different values re-pins it.
    /// Advanced layouts need one finite speaker position per channel.
    pub fn new(settings: LiveLoudnessSettings, channels: usize, sample_rate: u32) -> R<Self> {
        let mut normalizer = Self {
            settings,
            sample_rate: 0,
            channels: 0,
            kw_in: Vec::new(),
            kw_out: Vec::new(),
            weights: Vec::new(),
            window_frames: 0,
            in_sq_window: SlidingSum::new(0),
            out_sq_window: SlidingSum::new(0),
            in_peak_window: SlidingMax::new(0),
            out_peak_window: SlidingMax::new(0),
            frame_in_peaks: Vec::new(),
            frame_out_peaks: Vec::new(),
            prev_in: Vec::new(),
            prev_out: Vec::new(),
            phases: interpolation_phases(),
            gain: 1.0,
            target_gain: 1.0,
            last_reading: LiveLoudnessReading::default(),
        };
        normalizer.repin(channels, sample_rate)?;
        Ok(normalizer)
    }

    /// The settings the filter runs with.
    pub fn settings(&self) -> &LiveLoudnessSettings {
        &self.settings
    }

    /// Replace the settings. Target changes take effect on subsequent frames;
    /// a channel-weight change reinitializes measurement state.
    pub fn set_settings(&mut self, settings: LiveLoudnessSettings) -> R<()> {
        let previous = std::mem::replace(&mut self.settings, settings);
        if self.channels > 0 && self.sample_rate > 0 {
            if let Err(error) = self.repin(self.channels, self.sample_rate) {
                self.settings = previous;
                return Err(error);
            }
        }
        Ok(())
    }

    /// The readings the latest sliding 400 ms window produced.
    pub fn readings(&self) -> LiveLoudnessReading {
        self.last_reading.clone()
    }

    /// Re-pin the filter state to a channel layout and a sample rate. A call
    /// carrying the values already pinned is a no-op.
    fn repin(&mut self, channels: usize, sample_rate: u32) -> R<()> {
        if channels == 0 || sample_rate == 0 {
            return Err("live loudness needs a positive channel count and sample rate".into());
        }
        let weights = match self.settings.channel_positions.as_deref() {
            Some(positions) => {
                if positions.len() != channels {
                    return Err(format!(
                        "live loudness received {channels} channels but has {} speaker positions",
                        positions.len()
                    ));
                }
                disc_library::audio_restoration::speaker_measurement_weights(positions)?
            }
            None => measurement_weights(channels)?,
        };
        if self.channels == channels
            && self.sample_rate == sample_rate
            && !self.kw_in.is_empty()
            && self.weights == weights
        {
            return Ok(());
        }
        self.channels = channels;
        self.sample_rate = sample_rate;
        self.kw_in = (0..channels).map(|_| KWeighting::new(sample_rate)).collect();
        self.kw_out = (0..channels).map(|_| KWeighting::new(sample_rate)).collect();
        self.weights = weights;
        // EBU Tech 3341 §2.2 and BS.1770-6 Annex 1 use a 400 ms rectangular
        // window. Count complete PCM frames, with one frame as the smallest
        // nonempty processing unit.
        self.window_frames =
            ((sample_rate as f64 * LIVE_MOMENTARY_WINDOW_MS / 1000.0).round() as usize).max(1);
        self.in_sq_window = SlidingSum::new(self.window_frames);
        self.out_sq_window = SlidingSum::new(self.window_frames);
        self.in_peak_window = SlidingMax::new(self.window_frames);
        self.out_peak_window = SlidingMax::new(self.window_frames);
        self.frame_in_peaks.clear();
        self.frame_out_peaks.clear();
        self.prev_in = vec![vec![0.0; OVERSAMPLE_WIDTH - 1]; channels];
        self.prev_out = self.prev_in.clone();
        self.gain = 1.0;
        self.target_gain = 1.0;
        self.last_reading = LiveLoudnessReading::default();
        Ok(())
    }

    /// Process one buffer of live audio, in place, and report the latest
    /// sliding 400 ms momentary readings.
    ///
    /// `samples` is interleaved PCM at the i16 scale (plus or minus 32768);
    /// `channels` and `sample_rate` describe it. A buffer whose length is not
    /// an exact multiple of `channels` is refused with a scoped error without
    /// mutating `samples` or filter state.
    pub fn process(
        &mut self,
        samples: &mut [f64],
        channels: usize,
        sample_rate: u32,
    ) -> R<LiveLoudnessReading> {
        if channels == 0 || sample_rate == 0 {
            return Err("live loudness needs a positive channel count and sample rate".into());
        }
        if samples.len() % channels != 0 {
            return Err(format!(
                "live loudness received {} samples, which do not form whole frames of {channels} channels",
                samples.len()
            ));
        }
        if samples.is_empty() {
            return Ok(self.last_reading.clone());
        }
        self.repin(channels, sample_rate)?;
        self.last_reading.target_lufs = self.settings.target_lufs;
        self.last_reading.bypass = self.settings.bypass;
        self.last_reading.render_context = self.settings.render_context.clone();
        let tau = sample_rate as f64 / 1000.0 * self.settings.response_ms;
        let alpha = if tau > 0.0 { -(-1.0 / tau).exp_m1() } else { 1.0 };
        // Shared true-peak limiter guard (LIMITER_GUARD = 0.985, src/audio_restoration.rs,
        // docs/live-loudness.md) holds inter-sample peaks safely beneath ceiling_dbtp.
        let ceiling = 10f64.powf(self.settings.ceiling_dbtp / 20.0) * LIMITER_GUARD;
        let mut remaining = samples;
        while !remaining.is_empty() {
            // Split large buffers at the 400 ms momentary window boundary (and
            // finish filling the initial 400 ms window first) so true-peak
            // limiting stays local to at most one 400 ms window.
            let chunk_cap = if !self.in_sq_window.is_full() {
                self.window_frames - self.in_sq_window.len()
            } else {
                self.window_frames
            };
            let frames = (remaining.len() / channels).min(chunk_cap);
            let (block, rest) = remaining.split_at_mut(frames * channels);
            remaining = rest;
            for frame in block.chunks_exact(channels) {
                self.gain += (self.target_gain - self.gain) * alpha;
                let mut frame_in_sq = 0.0;
                for (ch, &sample) in frame.iter().enumerate() {
                    // Signed 16-bit PCM has 2^15 = 32768 negative full scale.
                    let x = sample / 32768.0;
                    let weighted = self.kw_in[ch].process(x);
                    frame_in_sq += self.weights[ch] * weighted * weighted;
                    self.prev_in[ch].push(x);
                    self.prev_out[ch].push(if self.settings.bypass { x } else { x * self.gain });
                }
                self.in_sq_window.push(frame_in_sq);
                if self.in_sq_window.is_full() {
                    let mean_sq = self.in_sq_window.sum() / self.window_frames as f64;
                    if mean_sq > 0.0 {
                        let input_lufs = loudness_of(mean_sq);
                        // Keep the BS.1770-6 Annex 1 -70 LUFS absolute gate on
                        // gain targeting so silence or sub-gate noise holds the
                        // last gain rather than amplifying noise or overflowing
                        // linear gain, while momentary meter readings stay ungated.
                        if input_lufs >= ABSOLUTE_GATE {
                            self.target_gain =
                                10f64.powf((self.settings.target_lufs - input_lufs) / 20.0);
                        }
                    }
                }
            }

            // Limit all channels together. Split each interpolated sample into
            // already emitted audio and the part still under our control.
            // Solve |past + scale * new| <= ceiling for a common scale. The
            // zero-padded tail also protects a stream that stops at this call.
            let mut scale = 1.0f64;
            let history = OVERSAMPLE_WIDTH - 1;
            let mut bypass_identical = self.settings.bypass;
            self.frame_in_peaks.clear();
            self.frame_in_peaks.resize(frames, 0.0);
            self.frame_out_peaks.clear();
            self.frame_out_peaks.resize(frames, 0.0);
            for ch in 0..channels {
                let input = &mut self.prev_in[ch];
                let output = &mut self.prev_out[ch];
                let ch_same = self.settings.bypass && input[..history] == output[..history];
                if !ch_same {
                    bypass_identical = false;
                }
                if !self.settings.bypass {
                    output.resize(output.len() + history, 0.0);
                }
                let limit_end = if self.settings.bypass { frames } else { frames + history };
                for i in 0..limit_end {
                    if i < frames {
                        let in_s = input[i + history].abs();
                        self.frame_in_peaks[i] = self.frame_in_peaks[i].max(in_s);
                        if ch_same {
                            self.frame_out_peaks[i] = self.frame_out_peaks[i].max(in_s);
                        } else if !self.settings.bypass {
                            let out_s = output[i + history].abs();
                            self.frame_out_peaks[i] = self.frame_out_peaks[i].max(out_s);
                            if out_s > ceiling {
                                scale = scale.min(ceiling / out_s);
                            }
                        }
                    }
                    let split = history.saturating_sub(i);
                    for phase in &self.phases {
                        if i < frames {
                            let x_abs = live_dot_full(&input[i..i + OVERSAMPLE_WIDTH], phase).abs();
                            self.frame_in_peaks[i] = self.frame_in_peaks[i].max(x_abs);
                            if ch_same {
                                self.frame_out_peaks[i] = self.frame_out_peaks[i].max(x_abs);
                            }
                        }
                        if !self.settings.bypass {
                            let window = &output[i..i + OVERSAMPLE_WIDTH];
                            let (past, new) = if split == 0 {
                                (0.0, live_dot_full(window, phase))
                            } else {
                                (
                                    live_dot(&window[..split], &phase[..split]),
                                    live_dot(&window[split..], &phase[split..]),
                                )
                            };
                            if i < frames {
                                self.frame_out_peaks[i] =
                                    self.frame_out_peaks[i].max((past + new).abs());
                            }
                            if (past + new * scale).abs() > ceiling && new != 0.0 {
                                // Attenuation spans silence (0) to unity (1).
                                // Negative gain would reverse polarity.
                                scale = scale.min(((ceiling.copysign(new) - past) / new).max(0.0));
                            }
                        }
                    }
                }
                if !self.settings.bypass {
                    // Remove only the temporary zero extension. Each FIR
                    // window retains width - 1 prior samples plus this block.
                    output.truncate(history + frames);
                }
                input.drain(..frames);
            }

            // Sum both K-weighted passes in the same frame/channel order so
            // identical bypassed samples give bit-identical meter readings.
            // Skip re-scanning oversampled output peaks when scale == 1.0 and
            // loop 1 already measured the exact unscaled output trajectory.
            let need_out_peak_rescan = scale != 1.0 || (self.settings.bypass && !bypass_identical);
            for i in 0..frames {
                self.in_peak_window.push(self.frame_in_peaks[i]);
                let mut frame_out_peak = if need_out_peak_rescan {
                    0.0
                } else {
                    self.frame_out_peaks[i]
                };
                let mut frame_out_sq = 0.0;
                for ch in 0..channels {
                    let output = &mut self.prev_out[ch];
                    let x = output[i + history] * scale;
                    output[i + history] = x;
                    if need_out_peak_rescan {
                        frame_out_peak = frame_out_peak.max(x.abs());
                        for phase in &self.phases {
                            let peak = live_dot_full(&output[i..i + OVERSAMPLE_WIDTH], phase).abs();
                            frame_out_peak = frame_out_peak.max(peak);
                        }
                    }
                    let weighted = self.kw_out[ch].process(x);
                    frame_out_sq += self.weights[ch] * weighted * weighted;
                    block[i * channels + ch] = x * 32768.0;
                }
                self.out_peak_window.push(frame_out_peak);
                self.out_sq_window.push(frame_out_sq);
            }
            for output in &mut self.prev_out {
                output.drain(..frames);
            }
            self.update_reading();
        }
        Ok(self.last_reading.clone())
    }

    fn update_reading(&mut self) {
        if !self.in_sq_window.is_full() {
            return;
        }
        // EBU Tech 3341 §2.2: momentary loudness is an ungated sliding 400 ms
        // window. Digital silence (zero energy) has no finite logarithm and
        // reports None rather than -inf or a fabricated level.
        let level = |power: f64| {
            let mean_sq = power / self.window_frames as f64;
            if mean_sq > 0.0 {
                let lufs = loudness_of(mean_sq);
                lufs.is_finite().then_some(lufs)
            } else {
                None
            }
        };
        let in_peak = self.in_peak_window.max();
        let out_peak = self.out_peak_window.max();
        self.last_reading = LiveLoudnessReading {
            target_lufs: self.settings.target_lufs,
            bypass: self.settings.bypass,
            input_lufs: level(self.in_sq_window.sum()),
            output_lufs: level(self.out_sq_window.sum()),
            input_peak_dbtp: (in_peak > 0.0).then(|| decibels(in_peak)),
            output_peak_dbtp: (out_peak > 0.0).then(|| decibels(out_peak)),
            render_context: self.settings.render_context.clone(),
        };
    }
}

#[inline(always)]
fn live_dot_full(samples: &[f64], taps: &[f64; OVERSAMPLE_WIDTH]) -> f64 {
    let s: &[f64; OVERSAMPLE_WIDTH] = match samples.try_into() {
        Ok(arr) => arr,
        Err(_) => return live_dot(samples, taps),
    };
    let mut sum = 0.0;
    let mut i = 0;
    // Each unrolled iteration reads four taps (i through i + 3).
    // The scalar loop below consumes every remaining tap.
    while i + 4 <= OVERSAMPLE_WIDTH {
        sum += s[i] * taps[i]
            + s[i + 1] * taps[i + 1]
            + s[i + 2] * taps[i + 2]
            + s[i + 3] * taps[i + 3];
        i += 4;
    }
    while i < OVERSAMPLE_WIDTH {
        sum += s[i] * taps[i];
        i += 1;
    }
    sum
}

#[inline]
fn live_dot(samples: &[f64], taps: &[f64]) -> f64 {
    let mut sum = 0.0;
    for i in 0..samples.len() {
        sum += samples[i] * taps[i];
    }
    sum
}

#[cfg(test)]
mod audio_loudness_tests {
    use super::*;

    /// A deterministic tone at the given frequency and amplitude.
    fn tone(samples: usize, sample_rate: u32, frequency: f64, amplitude: f64) -> Vec<f64> {
        (0..samples)
            .map(|n| {
                amplitude
                    * (2.0 * PI * frequency * n as f64 / sample_rate as f64).sin()
            })
            .collect()
    }

    /// The steady-state mean square of a filtered tone, after the transient.
    fn steady_mean_square(filter: &mut KWeighting, signal: &[f64], skip: usize) -> f64 {
        let mut sum = 0.0;
        let mut count = 0;
        for (index, &value) in signal.iter().enumerate() {
            let weighted = filter.process(value);
            if index >= skip {
                sum += weighted * weighted;
                count += 1;
            }
        }
        sum / count.max(1) as f64
    }

    /// The magnitude a two-pole section shows at one frequency.
    fn two_pole_magnitude(coefficients: [f64; 5], frequency: f64, sample_rate: f64) -> f64 {
        let w = 2.0 * PI * frequency / sample_rate;
        let (cos1, sin1) = (w.cos(), w.sin());
        let (cos2, sin2) = ((2.0 * w).cos(), (2.0 * w).sin());
        // e^{-jw} = cos(w) - j sin(w); e^{-j2w} = cos(2w) - j sin(2w).
        let num_re = coefficients[0] + coefficients[1] * cos1 + coefficients[2] * cos2;
        let num_im = -(coefficients[1] * sin1 + coefficients[2] * sin2);
        let den_re = 1.0 + coefficients[3] * cos1 + coefficients[4] * cos2;
        let den_im = -(coefficients[3] * sin1 + coefficients[4] * sin2);
        let num = (num_re * num_re + num_im * num_im).sqrt();
        let den = (den_re * den_re + den_im * den_im).sqrt();
        num / den
    }

    /// The magnitude the whole weighting filter shows at one frequency.
    fn k_weighting_magnitude(frequency: f64, sample_rate: f64) -> f64 {
        let (shelf, rumble) = k_weighting_coefficients(sample_rate as u32);
        two_pole_magnitude(shelf, frequency, sample_rate)
            * two_pole_magnitude(rumble, frequency, sample_rate)
    }

    #[test]
    fn the_forty_eight_kilohertz_coefficients_are_the_published_ones() {
        let (shelf, rumble) = k_weighting_coefficients(48000);
        for (index, expected) in PUBLISHED_SHELF.iter().enumerate() {
            assert!(
                (shelf[index] - expected).abs() < 1e-12,
                "shelf coefficient {index} drifted from the published value"
            );
        }
        for (index, expected) in PUBLISHED_RUMBLE.iter().enumerate() {
            assert!(
                (rumble[index] - expected).abs() < 1e-12,
                "rumble coefficient {index} drifted from the published value"
            );
        }
    }

    #[test]
    fn the_derived_coefficients_track_the_published_ones_at_forty_eight_kilohertz() {
        // The derived shelf is close to the published one but not exact, which
        // is why the published pair is held at the product's own rate.
        let derived = shelf_coefficients(48000.0);
        for index in 0..5 {
            assert!(
                (derived[index] - PUBLISHED_SHELF[index]).abs() < 1e-3,
                "the derived shelf drifted from the published shelf at coefficient {index}"
            );
        }
        let derived_rumble = rumble_coefficients(48000.0);
        for index in 0..5 {
            assert!(
                (derived_rumble[index] - PUBLISHED_RUMBLE[index]).abs() < 1e-6,
                "the derived rumble drifted from the published rumble at coefficient {index}"
            );
        }
    }

    #[test]
    fn the_weighting_filter_rejects_direct_current() {
        let mut weighting = KWeighting::new(48000);
        let mut last = 0.0;
        for _ in 0..48000 {
            last = weighting.process(0.5);
        }
        assert!(
            last.abs() < 1e-6,
            "the low-frequency removal let direct current through: {last}"
        );
    }

    #[test]
    fn the_weighting_filter_matches_its_coefficients_on_a_tone() {
        let signal = tone(48000, 48000, 1000.0, 1.0);
        let mut weighting = KWeighting::new(48000);
        let mean_square = steady_mean_square(&mut weighting, &signal, 4800);
        let expected = k_weighting_magnitude(1000.0, 48000.0).powi(2) / 2.0;
        let measured_loudness = loudness_of(mean_square);
        let expected_loudness = loudness_of(expected);
        assert!(
            (measured_loudness - expected_loudness).abs() < 0.05,
            "the weighting filter reads {measured_loudness} on a kilohertz tone, \
             expected {expected_loudness}"
        );
    }

    #[test]
    fn the_weighting_filter_attenuates_rumble_more_than_dialogue() {
        let low = tone(48000, 48000, 60.0, 1.0);
        let high = tone(48000, 48000, 1000.0, 1.0);
        let mut low_filter = KWeighting::new(48000);
        let mut high_filter = KWeighting::new(48000);
        let low_ms = steady_mean_square(&mut low_filter, &low, 4800);
        let high_ms = steady_mean_square(&mut high_filter, &high, 4800);
        assert!(
            low_ms < high_ms,
            "the rumble band reads {low_ms}, louder than the dialogue band {high_ms}"
        );
    }

    #[test]
    fn the_channel_weights_match_the_arrangements() {
        assert_eq!(measurement_weights(1).unwrap(), vec![1.0]);
        assert_eq!(measurement_weights(2).unwrap(), vec![1.0, 1.0]);
        assert_eq!(measurement_weights(3).unwrap(), vec![1.0, 1.0, 1.0]);
        assert_eq!(
            measurement_weights(4).unwrap(),
            vec![1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT]
        );
        assert_eq!(
            measurement_weights(5).unwrap(),
            vec![1.0, 1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT]
        );
        assert_eq!(
            measurement_weights(6).unwrap(),
            vec![1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT]
        );
        assert_eq!(
            measurement_weights(7).unwrap(),
            vec![
                1.0,
                1.0,
                1.0,
                0.0,
                SURROUND_WEIGHT,
                SURROUND_WEIGHT,
                SURROUND_WEIGHT
            ]
        );
        assert_eq!(
            measurement_weights(8).unwrap(),
            vec![
                1.0,
                1.0,
                1.0,
                0.0,
                SURROUND_WEIGHT,
                SURROUND_WEIGHT,
                SURROUND_WEIGHT,
                SURROUND_WEIGHT
            ]
        );
        assert!(
            measurement_weights(9).is_err(),
            "a channel count alone cannot define an advanced speaker layout"
        );
    }

    #[test]
    fn bs1770_annex_three_weights_follow_positions_and_exclude_lfe() {
        use disc_library::audio_restoration::{
            speaker_measurement_weights, LoudnessChannelPosition,
        };
        let positions = [
            LoudnessChannelPosition { azimuth_degrees: -60.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 60.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 120.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: -90.0, elevation_degrees: 30.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 90.0, elevation_degrees: -29.999, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 121.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 0.0, elevation_degrees: 0.0, low_frequency_effect: true },
        ];
        assert_eq!(
            speaker_measurement_weights(&positions).unwrap(),
            vec![1.41, 1.41, 1.41, 1.0, 1.41, 1.0, 0.0]
        );
        let invalid = [LoudnessChannelPosition {
            azimuth_degrees: 180.1,
            elevation_degrees: 0.0,
            low_frequency_effect: false,
        }];
        assert!(speaker_measurement_weights(&invalid).is_err());
    }

    /// Eleven equally spaced speakers, a layout no published channel order
    /// covers and one the standard weights cannot describe.
    fn eleven_speaker_positions() -> Vec<disc_library::audio_restoration::LoudnessChannelPosition> {
        (0..11)
            .map(|index| disc_library::audio_restoration::LoudnessChannelPosition {
                azimuth_degrees: -180.0 + 36.0 * index as f64,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            })
            .collect()
    }

    /// The weight one declared speaker position asks its channel to carry.
    fn declared_weight(
        position: &disc_library::audio_restoration::LoudnessChannelPosition,
    ) -> f64 {
        if position.low_frequency_effect {
            0.0
        } else if position.elevation_degrees.abs() < 30.0
            && (60.0..=120.0).contains(&position.azimuth_degrees.abs())
        {
            1.41
        } else {
            1.0
        }
    }

    /// An interleaved eleven-channel tone at the given amplitude.
    fn eleven_channel_tone(frames: usize, sample_rate: u32, amplitude: f64) -> Vec<f64> {
        let mut out = Vec::with_capacity(frames * 11);
        for frame in 0..frames {
            let value = amplitude
                * (2.0 * PI * 997.0 * frame as f64 / sample_rate as f64).sin();
            for _ in 0..11 {
                out.push(value);
            }
        }
        out
    }

    #[test]
    fn an_advanced_layout_is_measured_on_the_positions_it_declares() {
        use disc_library::audio_restoration::LoudnessChannelPosition;

        let signal = eleven_channel_tone(48000 * 4, 48000, 0.4);
        let positions = eleven_speaker_positions();
        let measured = measure_soundtrack_for(&signal, 11, 48000, Some(&positions)).unwrap();
        let loudness = measured.integrated.expect("the layout has loudness");
        assert!(
            (measured.true_peak - 20.0 * 0.4f64.log10()).abs() < 0.5,
            "an eleven-channel tone at 0.4 full scale must read near {} dBTP, it reads {}",
            20.0 * 0.4f64.log10(),
            measured.true_peak
        );

        // The same eleven speakers placed straight ahead carry less, because
        // the ones this layout spreads round the listener sit in the middle
        // layer. What the two declarations read apart is the ratio of the
        // weights they declare, and nothing else.
        let front = vec![
            LoudnessChannelPosition {
                azimuth_degrees: 0.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            };
            11
        ];
        let ahead = measure_soundtrack_for(&signal, 11, 48000, Some(&front)).unwrap();
        let declared = |list: &Vec<LoudnessChannelPosition>| {
            list.iter().map(declared_weight).sum::<f64>()
        };
        let apart = 10.0 * (declared(&positions) / declared(&front)).log10();
        assert!(
            (loudness - ahead.integrated.unwrap() - apart).abs() < 0.05,
            "the spread layout reads {loudness}, the one ahead {} reads {apart} LU quieter",
            ahead.integrated.unwrap()
        );
        assert!(
            measure_soundtrack(&signal, 11, 48000).is_err(),
            "eleven channels have no published layout to fall back on"
        );
    }

    #[test]
    fn an_undeclared_advanced_layout_is_refused_rather_than_weighted_equally() {
        let signal = eleven_channel_tone(4800, 48000, 0.4);
        let error = measure_soundtrack_for(&signal, 11, 48000, None)
            .expect_err("eleven channels without positions have no weights");
        assert!(
            error.contains("Annex 3"),
            "the refusal does not name the standard: {error}"
        );
        let positions = eleven_speaker_positions();
        let error = measure_soundtrack_for(&signal, 11, 48000, Some(&positions[..10]))
            .expect_err("a partial position map does not describe eleven channels");
        assert!(
            error.contains("got 10"),
            "the refusal does not say how many positions arrived: {error}"
        );
    }

    #[test]
    fn normalising_an_advanced_layout_uses_the_declared_positions() {
        let signal = eleven_channel_tone(48000 * 4, 48000, 0.4);
        let positions = eleven_speaker_positions();
        let settings = NormalizationSettings {
            target_lufs: -23.0,
            ceiling_db: -1.0,
            dialogue: None,
            channel_positions: positions.clone(),
        };
        let (output, report) = normalize_soundtrack(&signal, 11, 48000, &settings).unwrap();
        assert!(!report.compressed);
        let after = measure_soundtrack_for(&output, 11, 48000, Some(&positions)).unwrap();
        let after_lufs = after.integrated.expect("the normalised output has loudness");
        assert!(
            (after_lufs - (-23.0)).abs() < 0.5,
            "the normalised loudness reads {after_lufs}, target -23"
        );
        // A layout nobody described would be refused outright, so the positions
        // are what let this programme be normalised at all.
        let undeclared = NormalizationSettings {
            target_lufs: -23.0,
            ceiling_db: -1.0,
            dialogue: None,
            channel_positions: Vec::new(),
        };
        assert!(
            normalize_soundtrack(&signal, 11, 48000, &undeclared).is_err(),
            "an undeclared eleven-channel layout has no published weights"
        );
    }

    #[test]
    fn live_loudness_requires_positions_for_advanced_channels() {
        assert!(
            LiveLoudnessNormalizer::new(LiveLoudnessSettings::default(), 9, 48000).is_err(),
            "nine channels without a layout must be refused instead of measured equally"
        );
        let mut settings = LiveLoudnessSettings::default();
        settings.channel_positions = Some(vec![
            disc_library::audio_restoration::LoudnessChannelPosition {
                azimuth_degrees: 0.0,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            };
            8
        ]);
        assert!(
            LiveLoudnessNormalizer::new(settings, 9, 48000).is_err(),
            "a partial position map must not be applied to a wider PCM layout"
        );
    }

    #[test]
    fn live_loudness_rejects_invalid_layout_updates_without_losing_valid_state() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(LiveLoudnessSettings::default(), 2, 48000).unwrap();
        let mut invalid = LiveLoudnessSettings::default();
        invalid.channel_positions = Some(vec![disc_library::audio_restoration::LoudnessChannelPosition {
            azimuth_degrees: -30.0,
            elevation_degrees: 0.0,
            low_frequency_effect: false,
        }]);
        assert!(normalizer.set_settings(invalid).is_err());
        assert!(normalizer.settings().channel_positions.is_none());

        let reading = run_live_blocks(&mut normalizer, 0.05, 2, 48000, 1);
        assert!(reading.input_lufs.is_some(), "the prior standard layout remains usable");
    }

    #[test]
    fn live_loudness_measures_rendered_advanced_channels_and_reports_context() {
        use disc_library::audio_restoration::LoudnessChannelPosition;
        let positions = vec![
            LoudnessChannelPosition { azimuth_degrees: -30.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 30.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 0.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 0.0, elevation_degrees: 0.0, low_frequency_effect: true },
            LoudnessChannelPosition { azimuth_degrees: -90.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 90.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: -150.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: 150.0, elevation_degrees: 0.0, low_frequency_effect: false },
            LoudnessChannelPosition { azimuth_degrees: -45.0, elevation_degrees: 45.0, low_frequency_effect: false },
        ];
        let context = LiveLoudnessRenderContext {
            loudspeaker_configuration: "custom 9-channel layout".into(),
            rendering_algorithm: "product render path".into(),
        };
        let mut settings = live_settings(-23.0, -1.0, 400.0, true);
        settings.channel_positions = Some(positions);
        settings.render_context = Some(context.clone());
        let mut normalizer = LiveLoudnessNormalizer::new(settings, 9, 48000).unwrap();
        let reading = run_live_blocks(&mut normalizer, 0.05, 9, 48000, 4);
        let expected_weight_sum = 3.0 + 2.0 * SURROUND_WEIGHT + 3.0;
        let expected = loudness_of(
            k_weighting_magnitude(1000.0, 48000.0).powi(2)
                * 0.05f64.powi(2)
                / 2.0
                * expected_weight_sum,
        );
        let measured = reading.input_lufs.expect("rendered channels have a measured level");
        assert!(
            (measured - expected).abs() < 0.1,
            "position-weighted input {measured} must match Annex 3's expected {expected}"
        );
        assert_eq!(reading.render_context, Some(context));
    }

    #[test]
    fn a_uniform_programme_measures_its_own_loudness() {
        // A one kilohertz tone at a steady level: every 75%-overlapping 400 ms
        // block reads the same, so the integrated loudness is that level and
        // all `blocks - 3` overlapping blocks pass both gates.
        let signal = tone(48000 * 4, 48000, 1000.0, 0.3);
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        let expected =
            loudness_of(k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.3f64.powi(2) / 2.0);
        let integrated = report.integrated.expect("a tone passes both gates");
        assert!(
            (integrated - expected).abs() < 0.1,
            "the integrated loudness reads {integrated}, expected {expected}"
        );
        assert_eq!(report.gated_blocks, report.blocks - 3);
        assert!(report.max_momentary.is_some());
        assert!(report.max_short_term.is_some());
    }

    #[test]
    fn a_silent_programme_has_no_integrated_loudness() {
        let signal = vec![0.0f64; 48000];
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        assert_eq!(report.integrated, None);
        assert_eq!(report.gated_blocks, 0);
        assert!(report.true_peak.is_infinite() && report.true_peak < 0.0);
    }

    #[test]
    fn the_absolute_gate_drops_a_very_quiet_tail() {
        // Two loud seconds followed by one second of near silence. Under
        // ITU-R BS.1770-4 75%-overlapping 400 ms blocks (100 ms hop), the
        // 7 pure-quiet blocks fall below -70 LUFS while the 3 boundary overlap
        // blocks sit within 6 dB of the loud tone and survive (matching
        // ffmpeg -af ebur128 at ~-9.4 LUFS vs -9.06 LUFS loud-only).
        let loud = tone(48000 * 2, 48000, 1000.0, 0.5);
        let quiet = vec![1e-4f64; 48000];
        let mut signal = loud;
        signal.extend_from_slice(&quiet);
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        let integrated = report.integrated.expect("the loud part passes");
        let loud_only =
            loudness_of(k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.5f64.powi(2) / 2.0);
        assert!(
            (integrated - (loud_only - 0.34)).abs() < 0.1,
            "the quiet tail moved the integrated loudness to {integrated}, \
             expected ~{:.3} (loud_only {loud_only:.3})",
            loud_only - 0.34
        );
        assert!(report.gated_blocks < report.blocks - 3);
    }

    #[test]
    fn the_relative_gate_drops_a_block_ten_loudbelow_below_the_average() {
        // Two loud seconds followed by two seconds 15 dB quieter: under 75%
        // overlap all pure-quiet blocks sit below the -10 LU relative gate and
        // are dropped, leaving the loud blocks and the three boundary overlaps.
        let loud = tone(48000 * 2, 48000, 1000.0, 0.5);
        let quiet = tone(48000 * 2, 48000, 1000.0, 0.5 * 10f64.powf(-0.75));
        let mut signal = loud;
        signal.extend_from_slice(&quiet);
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        let integrated = report.integrated.expect("the loud part passes");
        let loud_only = loudness_of(
            k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.5f64.powi(2) / 2.0,
        );
        assert!(
            (integrated - (loud_only - 0.33)).abs() < 0.12,
            "the relative gate left the integrated loudness at {integrated}, \
             expected ~{:.3} (loud_only {loud_only:.3})",
            loud_only - 0.33
        );
        assert!(report.gated_blocks < report.blocks - 3);
    }

    #[test]
    fn seventy_five_percent_overlap_matches_burst_straddling_grid() {
        // 3x (0.2s silence + 0.4s 1 kHz tone at amp 0.5 + 0.6s silence) mono.
        // Without 75% overlap this reads ~-9.02 LUFS; BS.1770-4 / ebur128 reads ~-8.37 LUFS.
        let mut signal = Vec::new();
        for _ in 0..3 {
            signal.extend(std::iter::repeat_n(0.0, 4800 * 2));
            signal.extend(tone(4800 * 4, 48000, 1000.0, 0.5));
            signal.extend(std::iter::repeat_n(0.0, 4800 * 6));
        }
        let stereo: Vec<f64> = signal.iter().flat_map(|&v| [v, v]).collect();
        let report = measure_soundtrack(&stereo, 2, 48000).unwrap();
        let integrated = report.integrated.expect("bursts pass gating");
        assert!(
            (integrated - (-8.35)).abs() < 0.15,
            "straddling bursts read {integrated:.3} LUFS, expected ~-8.35 LUFS"
        );
    }

    #[test]
    fn three_point_zero_center_and_seven_point_one_lfe_follow_bs1770() {
        let frames = 48000 * 2;
        let center_tone = tone(frames, 48000, 1000.0, 0.25);
        let mono_lufs = measure_soundtrack(&center_tone, 1, 48000)
            .unwrap()
            .integrated
            .expect("mono measured");
        // 3.0 Center-only (L=0, R=0, C=0.25) must match mono (weight 1.0).
        let mut ch3 = vec![0.0f64; frames * 3];
        for f in 0..frames {
            ch3[f * 3 + 2] = center_tone[f];
        }
        let c3_lufs = measure_soundtrack(&ch3, 3, 48000)
            .unwrap()
            .integrated
            .expect("3.0 center must not be zero-weighted");
        assert!(
            (c3_lufs - mono_lufs).abs() < 1e-6,
            "3.0 center {c3_lufs} != mono {mono_lufs}"
        );

        // 7.1 LFE-only (ch3=0.5 @ 60 Hz) must be excluded (weight 0.0 -> None).
        let lfe_tone = tone(frames, 48000, 60.0, 0.5);
        let mut ch8_lfe = vec![0.0f64; frames * 8];
        for f in 0..frames {
            ch8_lfe[f * 8 + 3] = lfe_tone[f];
        }
        assert_eq!(
            measure_soundtrack(&ch8_lfe, 8, 48000).unwrap().integrated,
            None,
            "7.1 LFE-only signal must be excluded from integrated loudness"
        );

        // 7.1 surround channel (ch6 = Lsb) carries +1.49 dB (1.41 power weight).
        let mut ch8_sur = vec![0.0f64; frames * 8];
        for f in 0..frames {
            ch8_sur[f * 8 + 6] = center_tone[f];
        }
        let sur_lufs = measure_soundtrack(&ch8_sur, 8, 48000)
            .unwrap()
            .integrated
            .expect("7.1 surround measured");
        let expected_sur = mono_lufs + 10.0 * SURROUND_WEIGHT.log10();
        assert!(
            (sur_lufs - expected_sur).abs() < 1e-3,
            "7.1 surround {sur_lufs} != expected {expected_sur}"
        );
    }

    #[test]
    fn linked_limiter_and_compressor_preserve_stereo_balance() {
        let frames = 48000;
        let mut stereo = Vec::with_capacity(frames * 2);
        // 50 ms asymmetric Left-only transient (L/R = 4.750) surrounded by steady tone.
        let transient_start = 12000;
        let transient_end = 12000 + 2400;
        for f in 0..frames {
            let phase = (2.0 * PI * 1000.0 * f as f64 / 48000.0).sin();
            let (l_amp, r_amp) = if (transient_start..transient_end).contains(&f) {
                (0.95, 0.20)
            } else {
                (0.20, 0.20)
            };
            stereo.push(l_amp * phase);
            stereo.push(r_amp * phase);
        }

        let limited = limit_to_ceiling(
            &stereo,
            2,
            48000,
            -6.0,
            &LimiterSettings::default(),
        )
        .unwrap();
        let mut l_peak = 0.0f64;
        let mut r_peak = 0.0f64;
        for f in transient_start..transient_end {
            l_peak = l_peak.max(limited[f * 2].abs());
            r_peak = r_peak.max(limited[f * 2 + 1].abs());
        }
        assert!(
            ((l_peak / r_peak) - 4.75).abs() < 1e-5,
            "linked limiter shifted stereo balance: L/R = {:.6} (L={l_peak:.5}, R={r_peak:.5})",
            l_peak / r_peak
        );

        let compressed = compress(
            &stereo,
            2,
            48000,
            &CompressionSettings::legacy_dialogue(),
        )
        .unwrap();
        let mut cl_peak = 0.0f64;
        let mut cr_peak = 0.0f64;
        for f in transient_start..transient_end {
            cl_peak = cl_peak.max(compressed[f * 2].abs());
            cr_peak = cr_peak.max(compressed[f * 2 + 1].abs());
        }
        assert!(
            ((cl_peak / cr_peak) - 4.75).abs() < 1e-5,
            "linked compressor shifted stereo balance: L/R = {:.6}",
            cl_peak / cr_peak
        );
    }

    #[test]
    fn the_momentary_and_short_term_windows_track_a_step() {
        // A quiet first half and a loud second half: the momentary reading
        // follows the step and the short-term reading lags across it.
        let quiet = tone(48000 * 2, 48000, 1000.0, 0.1);
        let loud = tone(48000 * 2, 48000, 1000.0, 0.5);
        let mut signal = quiet;
        signal.extend_from_slice(&loud);
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        let quiet_level =
            loudness_of(k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.1f64.powi(2) / 2.0);
        let loud_level =
            loudness_of(k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.5f64.powi(2) / 2.0);
        let max_momentary = report.max_momentary.expect("a momentary reading");
        let max_short_term = report.max_short_term.expect("a short-term reading");
        assert!(
            (max_momentary - loud_level).abs() < 0.2,
            "the momentary peak reads {max_momentary}, the loud level is {loud_level}"
        );
        // The short-term average of the whole four seconds sits between the
        // two levels, below the loud level alone.
        assert!(
            max_short_term > quiet_level && max_short_term < loud_level,
            "the short-term peak {max_short_term} does not sit between the levels"
        );
    }

    #[test]
    fn a_steady_signal_reconstructs_exactly() {
        let phases = interpolation_phases();
        let channel = vec![0.42f64; 4096];
        let peaks = true_peaks(&channel, &phases);
        // Past the short edges the reconstruction of a steady signal is the
        // signal itself, because every phase sums to one. The first and last
        // half-widths see a shortened kernel, so they are left out.
        let full = &peaks[OVERSAMPLE_HALF..peaks.len() - OVERSAMPLE_HALF];
        for &peak in full {
            assert!(
                (peak - 0.42).abs() < 1e-9,
                "the steady signal reconstructed as {peak}"
            );
        }
    }

    #[test]
    fn the_true_peak_finds_a_peak_between_samples() {
        // A tone whose peak lands between two samples: the sample peak stays
        // below the tone's real peak, but the oversampled peak finds it.
        let signal: Vec<f64> = (0..4800)
            .map(|n| (PI * (n as f64 + 0.5) / 4.0).sin())
            .collect();
        let sample_peak = signal.iter().fold(0.0f64, |best, &v| best.max(v.abs()));
        let phases = interpolation_phases();
        let peaks = true_peaks(&signal, &phases);
        let true_peak = peaks.iter().copied().fold(0.0f64, f64::max);
        assert!(
            sample_peak < 0.93,
            "the sample peak {sample_peak} should sit below the tone's real peak"
        );
        assert!(
            true_peak > 0.98 && true_peak < 1.02,
            "the true peak {true_peak} should sit near the tone's real peak of one"
        );
        assert!(
            true_peak > sample_peak,
            "the true peak {true_peak} should exceed the sample peak {sample_peak}"
        );
    }

    #[test]
    fn the_true_peak_never_falls_below_the_sample_peak() {
        // A deterministic pseudo-random signal: the oversampled peak is always
        // at least the sample peak.
        let mut state = 0x2545F491F491F491u64;
        let signal: Vec<f64> = (0..8192)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let bits = (state >> 33) as f64;
                (bits / 9223372036854775808.0) * 2.0 - 1.0
            })
            .collect();
        let sample_peak = signal.iter().fold(0.0f64, |best, &v| best.max(v.abs()));
        let phases = interpolation_phases();
        let true_peak = true_peaks(&signal, &phases).iter().copied().fold(0.0f64, f64::max);
        assert!(
            true_peak >= sample_peak - 1e-9,
            "the true peak {true_peak} fell below the sample peak {sample_peak}"
        );
    }

    #[test]
    fn the_limiter_is_transparent_below_the_ceiling() {
        let signal = tone(4800 * 4, 48000, 1000.0, 0.2);
        let limited =
            limit_to_ceiling(&signal, 1, 48000, -1.0, &LimiterSettings::default()).unwrap();
        // The detector looks ahead but the output stays in step with the
        // input, so below the ceiling the limiter changes nothing at all.
        assert_eq!(limited.len(), signal.len());
        for (index, (&value, &expected)) in limited.iter().zip(signal.iter()).enumerate() {
            assert!(
                (value - expected).abs() < 1e-12,
                "the limiter altered a signal below the ceiling at {index}"
            );
        }
    }

    #[test]
    fn the_limiter_holds_a_true_peak_ceiling() {
        let signal = tone(4800 * 4, 48000, 1000.0, 2.0);
        let ceiling_db = -6.0;
        let ceiling = 10f64.powf(ceiling_db / 20.0);
        let limited =
            limit_to_ceiling(&signal, 1, 48000, ceiling_db, &LimiterSettings::default()).unwrap();
        // After the gain has closed, the oversampled peak sits at the ceiling.
        let phases = interpolation_phases();
        let true_peak = true_peaks(&limited[4800..], &phases)
            .iter()
            .copied()
            .fold(0.0f64, f64::max);
        assert!(
            true_peak <= ceiling * 1.05,
            "the limited true peak {true_peak} rose above the ceiling {ceiling}"
        );
        assert!(
            true_peak > ceiling * 0.5,
            "the limiter pulled the peak down too far: {true_peak}"
        );
    }

    #[test]
    fn the_limiter_releases_after_a_burst() {
        let silence = vec![0.0f64; 4800];
        let burst = tone(4800, 48000, 1000.0, 3.0);
        let mut signal = silence.clone();
        signal.extend_from_slice(&burst);
        signal.extend_from_slice(&silence);
        let limited =
            limit_to_ceiling(&signal, 1, 48000, -3.0, &LimiterSettings::default()).unwrap();
        // The trailing silence stays silence whatever the gain did.
        let tail = &limited[limited.len() - 2400..];
        let tail_peak = tail.iter().fold(0.0f64, |best, &v| best.max(v.abs()));
        assert!(
            tail_peak < 1e-6,
            "the limiter left {tail_peak} of noise in the trailing silence"
        );
    }

    #[test]
    fn the_compressor_gain_is_continuous_across_the_knee() {
        let settings = CompressionSettings {
            threshold_db: -18.0,
            ratio: 2.0,
            knee_db: 12.0,
            attack_ms: 20.0,
            release_ms: 250.0,
            makeup_db: 0.0,
        };
        let lower = settings.threshold_db - settings.knee_db / 2.0;
        let upper = settings.threshold_db + settings.knee_db / 2.0;
        // Below the knee the gain is unity.
        assert_eq!(compression_gain_db(lower - 6.0, &settings), 0.0);
        // At the knee edges the gain is continuous.
        let at_lower = compression_gain_db(lower, &settings);
        let just_below = compression_gain_db(lower - 1e-6, &settings);
        assert!(
            (at_lower - just_below).abs() < 1e-4,
            "the gain jumped at the lower knee: {at_lower} vs {just_below}"
        );
        let at_upper = compression_gain_db(upper, &settings);
        let just_above = compression_gain_db(upper + 1e-6, &settings);
        assert!(
            (at_upper - just_above).abs() < 1e-4,
            "the gain jumped at the upper knee: {at_upper} vs {just_above}"
        );
        // Above the knee the gain follows the ratio.
        let slope = 1.0 / settings.ratio - 1.0;
        let above = compression_gain_db(upper + 10.0, &settings);
        assert!(
            (above - slope * (upper + 10.0 - settings.threshold_db)).abs() < 1e-9,
            "the gain above the knee does not follow the ratio"
        );
    }

    #[test]
    fn the_compressor_is_transparent_below_the_threshold() {
        let settings = CompressionSettings::legacy_dialogue();
        // A signal well below the threshold passes through unchanged.
        let signal = tone(4800, 48000, 1000.0, 10f64.powf(-24.0 / 20.0));
        let compressed = compress(&signal, 1, 48000, &settings).unwrap();
        for (index, &value) in compressed.iter().enumerate().skip(2400) {
            assert!(
                (value - signal[index]).abs() < 1e-4,
                "the compressor altered a signal below the threshold at {index}"
            );
        }
    }

    #[test]
    fn the_compressor_pulls_down_a_loud_signal() {
        let mut settings = CompressionSettings::legacy_dialogue();
        settings.makeup_db = 0.0;
        let signal = tone(4800 * 2, 48000, 1000.0, 0.8);
        let compressed = compress(&signal, 1, 48000, &settings).unwrap();
        // A signal well above the threshold comes back smaller.
        let out_peak = compressed[2400..].iter().fold(0.0f64, |best, &v| best.max(v.abs()));
        assert!(
            out_peak < 0.8,
            "the compressor left a loud signal at {out_peak}"
        );
    }

    #[test]
    fn the_compressor_makeup_raises_a_quiet_signal() {
        let settings = CompressionSettings {
            makeup_db: 12.0,
            ..CompressionSettings::legacy_dialogue()
        };
        let signal = vec![0.01f64; 4800];
        let compressed = compress(&signal, 1, 48000, &settings).unwrap();
        let expected = 0.01 * 10f64.powf(12.0 / 20.0);
        for &value in &compressed[240..] {
            assert!(
                (value - expected).abs() < 1e-6,
                "the make-up gain did not raise the signal to {expected}"
            );
        }
    }

    #[test]
    fn the_drift_estimator_reads_a_constant_offset() {
        let mut tracker = DriftTracker::new();
        for second in 0..5 {
            tracker.observe(90000 * second + 4500, 90000 * second);
        }
        let estimate = tracker.estimate().unwrap();
        assert_eq!(estimate.anchors, 5);
        assert!(
            estimate.rate.abs() < 1e-6,
            "a constant offset showed a rate of {}",
            estimate.rate
        );
        assert!(
            (estimate.offset_ticks - 4500.0).abs() < 1e-6,
            "the offset reads {}",
            estimate.offset_ticks
        );
    }

    #[test]
    fn the_drift_estimator_reads_a_steady_rate() {
        let mut tracker = DriftTracker::new();
        // The offset grows by ninety ticks a second on top of a fixed lead.
        for second in 0..10 {
            let offset = 1000.0 + 90.0 * second as f64;
            tracker.observe(90000 * second + offset as i64, 90000 * second);
        }
        let estimate = tracker.estimate().unwrap();
        assert!(
            (estimate.rate - 90.0).abs() < 1e-6,
            "the rate reads {}, expected ninety",
            estimate.rate
        );
        assert!(
            (estimate.offset_ticks - 1000.0).abs() < 1e-3,
            "the offset reads {}",
            estimate.offset_ticks
        );
    }

    #[test]
    fn the_drift_estimator_ignores_one_bad_anchor() {
        let mut tracker = DriftTracker::new();
        for second in 0..9 {
            let offset = 2000.0 + 50.0 * second as f64;
            tracker.observe(90000 * second + offset as i64, 90000 * second);
        }
        // One anchor wildly out of line.
        tracker.observe(90000 * 9 + 900000, 90000 * 9);
        let estimate = tracker.estimate().unwrap();
        assert!(
            (estimate.rate - 50.0).abs() < 1e-6,
            "the bad anchor moved the rate to {}",
            estimate.rate
        );
    }

    #[test]
    fn the_drift_estimator_handles_a_single_anchor() {
        let mut tracker = DriftTracker::new();
        tracker.observe(50000, 45000);
        let estimate = tracker.estimate().unwrap();
        assert_eq!(estimate.anchors, 1);
        assert_eq!(estimate.rate, 0.0);
        assert_eq!(estimate.offset_ticks, 5000.0);
    }

    #[test]
    fn the_drift_estimator_reads_no_anchors_as_an_error() {
        let tracker = DriftTracker::new();
        assert!(tracker.estimate().is_err());
    }

    #[test]
    fn the_drift_tracker_unwraps_a_rollover() {
        let mut tracker = DriftTracker::new();
        // The sound clock is near the top of the modulus and rolls over while
        // the picture clock does not; the unwrapping keeps the offset put.
        let start = CLOCK_MODULUS - 45000;
        tracker.observe(start, 1000);
        tracker.observe(start + 90000 - CLOCK_MODULUS, 91000);
        let estimate = tracker.estimate().unwrap();
        assert_eq!(estimate.anchors, 2);
        assert!(
            estimate.rate.abs() < 1e-6,
            "the rollover showed a rate of {}",
            estimate.rate
        );
    }

    #[test]
    fn the_drift_correction_carries_an_offset_and_a_ratio() {
        let mut tracker = DriftTracker::new();
        for second in 0..6 {
            let offset = 3000.0 + 45.0 * second as f64;
            tracker.observe(90000 * second + offset as i64, 90000 * second);
        }
        let correction = tracker.correct(48000).unwrap();
        assert_eq!(correction.offset_ticks, 3000);
        let expected_ratio = 1.0 - 45.0 / 90000.0;
        assert!(
            (correction.resample_ratio - expected_ratio).abs() < 1e-9,
            "the ratio reads {}",
            correction.resample_ratio
        );
    }

    #[test]
    fn resampling_holds_a_steady_signal() {
        let signal = vec![0.6f64; 1000];
        let resampled = resample(&signal, 0.999);
        assert!(!resampled.is_empty());
        for &value in &resampled {
            assert!((value - 0.6).abs() < 1e-9, "the steady signal moved");
        }
    }

    #[test]
    fn resampling_holds_a_steady_slope() {
        let signal: Vec<f64> = (0..1000).map(|n| n as f64 * 0.01).collect();
        let resampled = resample(&signal, 1.0);
        assert_eq!(resampled, signal);
        let stretched = resample(&signal, 0.5);
        // A stretched slope is still a slope at twice the length.
        assert_eq!(stretched.len(), signal.len() * 2 - 1);
        for window in stretched.windows(2) {
            let step = window[1] - window[0];
            assert!(step > 0.0, "the stretched slope broke");
        }
    }

    #[test]
    fn resampling_scales_the_length_by_the_ratio() {
        let signal = vec![0.0f64; 1000];
        let shorter = resample(&signal, 2.0);
        assert_eq!(shorter.len(), 500);
        let longer = resample(&signal, 0.5);
        assert_eq!(longer.len(), 1999);
    }

    #[test]
    fn a_quiet_soundtrack_is_brought_up_to_the_target() {
        let signal = tone(48000 * 3, 48000, 1000.0, 0.05);
        let settings = NormalizationSettings {
            target_lufs: -23.0,
            ceiling_db: -1.0,
            dialogue: None,
            channel_positions: Vec::new(),
        };
        let (output, report) = normalize_soundtrack(&signal, 1, 48000, &settings).unwrap();
        let measured = report.measured_lufs.expect("the source has loudness");
        assert!(
            (report.applied_gain_db - (-23.0 - measured)).abs() < 1e-9,
            "the applied gain does not match the loudness gap"
        );
        let after = measure_soundtrack(&output, 1, 48000).unwrap();
        let after_lufs = after.integrated.expect("the normalised output has loudness");
        assert!(
            (after_lufs - (-23.0)).abs() < 0.5,
            "the normalised loudness reads {after_lufs}, target -23"
        );
        assert!(
            report.true_peak_after <= settings.ceiling_db + 0.5,
            "the normalised true peak {} rose above the ceiling",
            report.true_peak_after
        );
    }

    #[test]
    fn normalising_an_empty_soundtrack_is_an_error() {
        let settings = NormalizationSettings {
            target_lufs: -23.0,
            ceiling_db: -1.0,
            dialogue: None,
            channel_positions: Vec::new(),
        };
        assert!(normalize_soundtrack(&[], 1, 48000, &settings).is_err());
    }

    #[test]
    fn normalising_with_compression_reports_it() {
        let signal = tone(48000 * 3, 48000, 1000.0, 0.05);
        let settings = NormalizationSettings {
            target_lufs: -23.0,
            ceiling_db: -1.0,
            dialogue: Some(CompressionSettings::legacy_dialogue()),
            channel_positions: Vec::new(),
        };
        let (output, report) =
            normalize_soundtrack(&signal, 1, 48000, &settings).unwrap();
        assert!(report.compressed);
        assert_eq!(output.len(), signal.len());
        assert!(
            report.true_peak_after <= settings.ceiling_db + 0.5,
            "the compressed output true peak {} rose above the ceiling",
            report.true_peak_after
        );
    }

    #[test]
    fn the_pcm_round_trip_holds_the_signal() {
        let signal: Vec<f64> = (0..1000)
            .map(|n| ((n as f64 * 0.01).sin()) * 0.9)
            .collect();
        let bytes = to_pcm16(&signal);
        assert_eq!(bytes.len(), signal.len() * 2);
        let decoded = from_pcm16(&bytes).unwrap();
        assert_eq!(decoded.len(), signal.len());
        for (index, (&value, &original)) in decoded.iter().zip(signal.iter()).enumerate() {
            assert!(
                (value - original).abs() < 1.0 / 32767.0 + 1e-9,
                "sample {index} drifted in the round trip"
            );
        }
    }

    #[test]
    fn the_pcm_decoder_clamps_out_of_range_values() {
        let bytes = to_pcm16(&[2.0, -2.0, 0.0]);
        let decoded = from_pcm16(&bytes).unwrap();
        assert!(decoded[0] > 0.999 && decoded[0] <= 1.0);
        assert!(decoded[1] < -0.999 && decoded[1] >= -1.0);
        assert!(decoded[2].abs() < 1e-9);
    }

    #[test]
    fn an_odd_byte_count_is_refused() {
        assert!(from_pcm16(&[0u8; 3]).is_err());
    }

    #[test]
    fn the_clock_helpers_convert_ticks_and_seconds() {
        assert_eq!(seconds_to_ticks(1.0), 90000);
        assert_eq!(ticks_to_seconds(90000), 1.0);
        assert!((ticks_to_seconds(45000) - 0.5).abs() < 1e-9);
        assert_eq!(seconds_to_ticks(0.5), 45000);
    }

    #[test]
    fn a_bad_channel_count_or_rate_is_refused() {
        let signal = tone(4800, 48000, 1000.0, 0.5);
        assert!(measure_soundtrack(&signal, 0, 48000).is_err());
        assert!(measure_soundtrack(&signal, 1, 4000).is_err());
        assert!(measure_soundtrack(&[], 1, 48000).is_err());
        assert!(measure_soundtrack(&[0.0; 3], 2, 48000).is_err());
    }

    // -- capture-live-loudness: the live loudness filter -------------------

    /// The settings one live loudness filter runs with.
    fn live_settings(
        target_lufs: f64,
        ceiling_dbtp: f64,
        response_ms: f64,
        bypass: bool,
    ) -> LiveLoudnessSettings {
        LiveLoudnessSettings {
            target_lufs,
            ceiling_dbtp,
            response_ms,
            bypass,
            channel_positions: None,
            render_context: None,
        }
    }

    /// Feed a continuous 1 kHz tone through the live filter for `blocks`
    /// momentary blocks in one pass, and return the last block's readings.
    fn run_live_blocks(
        normalizer: &mut LiveLoudnessNormalizer,
        amplitude: f64,
        channels: usize,
        sample_rate: u32,
        blocks: usize,
    ) -> LiveLoudnessReading {
        let block_frames = (sample_rate as usize * 400) / 1000;
        let total = block_frames * blocks;
        let mut buf: Vec<f64> = (0..total * channels)
            .map(|n| {
                let frame = n / channels;
                let phase = 2.0 * PI * 1000.0 * frame as f64 / sample_rate as f64;
                amplitude * phase.sin() * 32768.0
            })
            .collect();
        normalizer.process(&mut buf, channels, sample_rate).unwrap()
    }

    #[test]
    fn live_loudness_normalizes_a_quiet_tone_toward_its_target() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 1, 48000).unwrap();
        let reading = run_live_blocks(&mut normalizer, 0.05, 1, 48000, 4);
        let input = reading.input_lufs.expect("input loudness reported");
        let output = reading.output_lufs.expect("output loudness reported");
        assert!(input < -25.0, "the tone should start quiet, got {input}");
        assert!(
            (output - (-23.0)).abs() < 1.0,
            "output {output} should hold the -23 LUFS target"
        );
        assert!(
            (output - (-23.0)).abs() < (input - (-23.0)).abs(),
            "output {output} should be closer to the target than input {input}"
        );
        assert!(reading.input_peak_dbtp.is_some(), "input peak reported");
        assert!(reading.output_peak_dbtp.is_some(), "output peak reported");
    }

    #[test]
    fn live_loudness_counts_frames_and_links_stereo_across_callbacks() {
        let mut filter = LiveLoudnessNormalizer::new(live_settings(-23.0, -6.0, 400.0, false), 2, 48000).unwrap();
        let mut signal = Vec::new();
        for n in 0..38400 {
            let x = if n < 19200 { 500.0 } else { 30000.0 }
                * (PI * (n as f64 + 0.5) / 2.0).sin();
            signal.extend([x, -x / 2.0]);
        }
        let (first, second) = signal.split_at_mut(38400);
        assert!(filter.process(&mut first[..38398], 2, 48000).unwrap().input_lufs.is_none());
        assert!(filter.process(&mut first[38398..], 2, 48000).unwrap().input_lufs.is_some());
        for chunk in second.chunks_mut(2 * 127) {
            filter.process(chunk, 2, 48000).unwrap();
        }
        let reading = filter.readings();
        assert!(reading.input_peak_dbtp.unwrap() > -1.0);
        assert!(reading.output_peak_dbtp.unwrap() <= -6.0);
        assert!(second.chunks_exact(2).all(|pair| pair[0] == -2.0 * pair[1]));
        let left: Vec<_> = signal.iter().step_by(2).map(|s| s / 32768.0).collect();
        let peak = true_peaks(&left, &interpolation_phases()).into_iter().fold(0.0, f64::max);
        assert!((-7.0..=-6.0).contains(&decibels(peak)), "peak {}", decibels(peak));
    }

    #[test]
    fn live_loudness_recovers_after_a_quieter_source_section() {
        let mut filter = LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 1, 48000).unwrap();
        run_live_blocks(&mut filter, 0.5, 1, 48000, 3);
        let quiet = run_live_blocks(&mut filter, 0.015, 1, 48000, 3);
        assert!((quiet.output_lufs.unwrap() + 23.0).abs() < 0.2);
    }

    #[test]
    fn live_loudness_preserves_sample_count_and_channel_layout() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 400.0, false), 2, 48000).unwrap();
        let block_frames = 19200;
        let mut buf = vec![1000.0f64; block_frames * 2];
        let before = buf.len();
        let _ = normalizer.process(&mut buf, 2, 48000).unwrap();
        assert_eq!(
            buf.len(),
            before,
            "the filter must not add or drop a sample, so A/V stays in step"
        );
        assert_eq!(buf.len() % 2, 0, "the channel layout must be preserved");
        assert!(buf.iter().all(|v| v.is_finite()), "every sample stays finite");
    }

    #[test]
    fn live_loudness_silence_produces_no_invalid_samples() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 400.0, false), 1, 48000).unwrap();
        let mut buf = vec![0.0f64; 19200 * 3];
        let reading = normalizer.process(&mut buf, 1, 48000).unwrap();
        assert!(
            buf.iter().all(|v| v.is_finite()),
            "silence must not produce a non-finite sample"
        );
        assert!(
            buf.iter().all(|v| *v == 0.0),
            "silence must stay silent, not chase a level that is not there"
        );
        assert!(
            reading.input_lufs.is_none(),
            "a silent block reports no level rather than a fabricated one"
        );
        assert!(reading.output_lufs.is_none());
    }

    #[test]
    fn live_loudness_bypass_passes_audio_through_and_keeps_meters() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 400.0, true), 1, 48000).unwrap();
        let signal = tone(19200, 48000, 1000.0, 0.2);
        let mut buf: Vec<f64> = signal.iter().map(|v| v * 32768.0).collect();
        let before = buf.clone();
        let reading = normalizer.process(&mut buf, 1, 48000).unwrap();
        for (after, original) in buf.iter().zip(before.iter()) {
            assert!(
                (after - original).abs() < 1.0,
                "bypass must pass the audio through untouched"
            );
        }
        assert!(
            reading.input_lufs.is_some(),
            "the meters keep reading under bypass"
        );
        assert_eq!(
            reading.input_lufs, reading.output_lufs,
            "a bypassed output reads as its input"
        );
    }

    #[test]
    fn live_loudness_holds_the_true_peak_under_its_ceiling() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(10.0, -6.0, 0.0, false), 1, 48000).unwrap();
        let reading = run_live_blocks(&mut normalizer, 0.1, 1, 48000, 4);
        let peak = reading.output_peak_dbtp.expect("output peak reported");
        assert!(
            peak <= -5.5,
            "output peak {peak} dBTP should hold under the -6 dBTP ceiling"
        );
    }

    #[test]
    fn live_loudness_response_time_controls_the_smoothing() {
        let mut fast =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 1, 48000).unwrap();
        let mut slow =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 5000.0, false), 1, 48000).unwrap();
        let fast_reading = run_live_blocks(&mut fast, 0.05, 1, 48000, 3);
        let slow_reading = run_live_blocks(&mut slow, 0.05, 1, 48000, 3);
        let fast_out = fast_reading.output_lufs.expect("fast output");
        let slow_out = slow_reading.output_lufs.expect("slow output");
        let fast_error = (fast_out - (-23.0)).abs();
        let slow_error = (slow_out - (-23.0)).abs();
        assert!(
            fast_error < slow_error,
            "the instant response ({fast_out}) should converge faster than the 5 s response ({slow_out})"
        );
        assert!(
            fast_error < 1.0,
            "the instant response should hold the target, got {fast_out}"
        );
    }

    #[test]
    fn live_loudness_keeps_each_channel_of_a_stereo_source() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 2, 48000).unwrap();
        let reading = run_live_blocks(&mut normalizer, 0.05, 2, 48000, 4);
        let output = reading.output_lufs.expect("output loudness reported");
        assert!(
            (output - (-23.0)).abs() < 1.0,
            "a stereo source normalizes to the target, got {output}"
        );
    }

    #[test]
    fn live_loudness_stereo_reads_the_channel_sum_not_the_average() {
        // BS.1770-4 sums the weighted channel powers, so two identical
        // channels read 3.01 dB above one channel alone. The live meter has
        // to report that sum: when it divided the accumulated power by the
        // interleaved sample count it averaged the channels instead, reading
        // a stereo source 3 dB low and sending the filter's target 3 dB high
        // against the recording measured back. This pins the convention to the
        // published loudness the target and the read-back share.
        let amplitude = 0.05_f64;
        let mut mono =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 1, 48000).unwrap();
        let mut stereo =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 2, 48000).unwrap();
        let mono_input = run_live_blocks(&mut mono, amplitude, 1, 48000, 2)
            .input_lufs
            .expect("the mono input reads");
        let stereo_input = run_live_blocks(&mut stereo, amplitude, 2, 48000, 2)
            .input_lufs
            .expect("the stereo input reads");
        let gap = stereo_input - mono_input;
        assert!(
            (gap - 3.01).abs() < 0.2,
            "stereo {stereo_input} must read 3.01 dB above mono {mono_input} (gap {gap}), \
             the BS.1770 channel sum, not the channel average"
        );
    }

    #[test]
    fn live_loudness_momentary_is_ungated_sliding_window_while_integrated_stays_gated() {
        // EBU Tech 3341 §2.2: momentary loudness is an ungated sliding 400 ms
        // window, so a tone below the -70 LUFS BS.1770-6 integrated gate must
        // still produce a finite momentary reading while integrated loudness
        // remains gated to None.
        let sample_rate = 48_000u32;
        let window_frames = 19_200usize; // 400 ms at 48 kHz
        let sub_gate_amp = 1e-4_f64; // ~ -83.7 LUFS at 1 kHz mono
        let unit_signal = tone(window_frames * 2, sample_rate, 1000.0, sub_gate_amp);
        let offline = measure_soundtrack(&unit_signal, 1, sample_rate).unwrap();
        assert!(
            offline.integrated.is_none(),
            "BS.1770-6 integrated loudness must remain gated below -70 LUFS, got {:?}",
            offline.integrated
        );
        let offline_momentary = offline
            .max_momentary
            .expect("offline momentary reading populated");
        assert!(
            offline_momentary < ABSOLUTE_GATE,
            "sub-gate signal should measure below -70 LUFS, got {offline_momentary}"
        );

        let mut quiet_filter =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 1, sample_rate)
                .unwrap();
        let mut quiet_buf: Vec<f64> = unit_signal.iter().map(|v| v * 32768.0).collect();
        let quiet_reading = quiet_filter
            .process(&mut quiet_buf, 1, sample_rate)
            .unwrap();
        let sub_in = quiet_reading
            .input_lufs
            .expect("ungated momentary input must report sub--70 LUFS levels");
        let sub_out = quiet_reading
            .output_lufs
            .expect("ungated momentary output must report sub--70 LUFS levels");
        assert!(
            sub_in < ABSOLUTE_GATE && sub_in.is_finite(),
            "input momentary should be finite and below -70 LUFS, got {sub_in}"
        );
        assert!(
            (sub_in - offline_momentary).abs() < 0.2,
            "live momentary {sub_in} should match offline momentary {offline_momentary}"
        );
        assert!(
            (sub_out - sub_in).abs() < 0.2,
            "gain targeting keeps the -70 LUFS programme gate and holds unity on sub-gate noise: in={sub_in}, out={sub_out}"
        );

        // Sliding 400 ms window check: after 400 ms at amplitude 0.05, a 100 ms
        // (1/4 window) step to amplitude 0.2 (+12.04 dB) must update the
        // momentary reading immediately rather than waiting for a full 400 ms
        // non-overlapping block boundary.
        let mut slide =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, true), 1, sample_rate)
                .unwrap();
        let make_chunk = |start_frame: usize, frames: usize, amp: f64| -> Vec<f64> {
            (start_frame..start_frame + frames)
                .map(|n| {
                    let phase = 2.0 * PI * 1000.0 * n as f64 / sample_rate as f64;
                    amp * phase.sin() * 32768.0
                })
                .collect()
        };
        let hop = 4_800usize; // 100 ms (EBU Tech 3341 §2.2 >= 10 Hz update rate)
        let mut base = make_chunk(0, window_frames, 0.05);
        let r0 = slide
            .process(&mut base, 1, sample_rate)
            .unwrap()
            .input_lufs
            .expect("initial 400 ms reading");

        let mut step1 = make_chunk(window_frames, hop, 0.2);
        let r1 = slide
            .process(&mut step1, 1, sample_rate)
            .unwrap()
            .input_lufs
            .expect("sliding reading after 100 ms hop");
        // 300 ms at 0.05 + 100 ms at 0.2 -> energy ratio (3*0.05^2 + 0.2^2)/(4*0.05^2) = 4.75.
        let expected_step1 = 10.0 * 4.75_f64.log10();
        assert!(
            ((r1 - r0) - expected_step1).abs() < 0.3,
            "after 100 ms hop, sliding window delta {:.2} LU must match {expected_step1:.2} LU",
            r1 - r0
        );

        let mut step2 = make_chunk(window_frames + hop, hop, 0.2);
        let r2 = slide
            .process(&mut step2, 1, sample_rate)
            .unwrap()
            .input_lufs
            .expect("sliding reading after 200 ms");
        // 200 ms at 0.05 + 200 ms at 0.2 -> energy ratio (2*0.05^2 + 2*0.2^2)/(4*0.05^2) = 8.5.
        let expected_step2 = 10.0 * 8.5_f64.log10();
        assert!(
            ((r2 - r0) - expected_step2).abs() < 0.3,
            "after 200 ms, sliding window delta {:.2} LU must match {expected_step2:.2} LU",
            r2 - r0
        );

        let mut step3 = make_chunk(window_frames + 2 * hop, 2 * hop, 0.2);
        let r3 = slide
            .process(&mut step3, 1, sample_rate)
            .unwrap()
            .input_lufs
            .expect("sliding reading after full 400 ms");
        // Full 400 ms at 0.2 -> 4x amplitude = +12.041 dB.
        let expected_full = 20.0 * 4.0_f64.log10();
        assert!(
            ((r3 - r0) - expected_full).abs() < 0.2,
            "after 400 ms, sliding window delta {:.2} LU must match {expected_full:.2} LU",
            r3 - r0
        );
    }

    #[test]
    fn live_loudness_rejects_partial_pcm_frames_without_mutating_state() {
        let mut normalizer =
            LiveLoudnessNormalizer::new(live_settings(-23.0, -1.0, 0.0, false), 2, 48_000).unwrap();
        let before = run_live_blocks(&mut normalizer, 0.05, 2, 48_000, 1);
        assert!(before.input_lufs.is_some());

        let mut partial_three = vec![1000.0, 2000.0, 3000.0];
        let original_three = partial_three.clone();
        let err_three = normalizer
            .process(&mut partial_three, 2, 48_000)
            .expect_err("3 samples for 2 channels must be rejected");
        assert!(err_three.contains("whole frames"), "{err_three}");
        assert_eq!(
            partial_three, original_three,
            "rejected partial frame must leave caller buffer untouched"
        );
        assert_eq!(
            normalizer.readings(),
            before,
            "rejected partial frame must leave previous valid reading untouched"
        );

        let mut partial_one = vec![500.0];
        let original_one = partial_one.clone();
        let err_one = normalizer
            .process(&mut partial_one, 2, 48_000)
            .expect_err("1 sample for 2 channels must be rejected");
        assert!(err_one.contains("whole frames"), "{err_one}");
        assert_eq!(partial_one, original_one);
        assert_eq!(normalizer.readings(), before);

        // Scoped failure isolation: a subsequent valid buffer continues normally.
        let after = run_live_blocks(&mut normalizer, 0.05, 2, 48_000, 1);
        assert!(after.output_lufs.is_some());
    }
}
