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

