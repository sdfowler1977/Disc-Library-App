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

/// The four-times oversampled peak kernel: a symmetric windowed interpolation
/// with a half-width of this many taps, a Kaiser shaping of this strength and
/// a support radius slightly wider than the taps so the window tapers away
/// before it is cut.
const OVERSAMPLE_HALF: usize = 14;
const OVERSAMPLE_WIDTH: usize = 2 * OVERSAMPLE_HALF + 1;
const OVERSAMPLE_WINDOW: f64 = 10.0;
const OVERSAMPLE_RADIUS: f64 = 15.4;

/// The ticks of the programme stream clock in one second, and the modulus a
/// presentation timestamp wraps at.
const CLOCK_TICKS_PER_SECOND: i64 = 90000;
const CLOCK_MODULUS: i64 = 1i64 << 33;

/// The modified Bessel function of the first kind at zero order, by its
/// series. It shapes the interpolation kernel.
fn bessel_zero(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for step in 1..80 {
        term *= x * x / (4.0 * (step * step) as f64);
        sum += term;
    }
    sum
}

/// The four interpolation phases of the true-peak kernel.
///
/// Each phase holds one quarter-sample position between two samples, so the
/// four together cover every position a codec can put a peak. The kernel is a
/// sinc shaped by a window so the taps stay finite, and each phase is scaled
/// to sum to one so a steady signal reconstructs exactly.
fn interpolation_phases() -> [[f64; OVERSAMPLE_WIDTH]; 4] {
    let scale = bessel_zero(OVERSAMPLE_WINDOW);
    let mut phases = [[0.0f64; OVERSAMPLE_WIDTH]; 4];
    for (phase_index, row) in phases.iter_mut().enumerate() {
        let phase = phase_index as f64 / 4.0;
        let mut sum = 0.0;
        for (index, tap) in row.iter_mut().enumerate() {
            let offset = OVERSAMPLE_HALF as f64 - index as f64;
            let argument = offset + phase;
            let sinc = if argument == 0.0 {
                1.0
            } else {
                (PI * argument).sin() / (PI * argument)
            };
            let edge = (offset / OVERSAMPLE_RADIUS).abs().min(1.0);
            let window =
                bessel_zero(OVERSAMPLE_WINDOW * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
            *tap = sinc * window;
            sum += *tap;
        }
        if sum != 0.0 {
            for tap in row.iter_mut() {
                *tap /= sum;
            }
        }
    }
    phases
}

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

/// The part one channel plays in a measurement, by the number of channels the
/// soundtrack carries. A front channel counts once, a surround channel counts
/// at the published surround weight and the low-frequency effects channel
/// counts not at all.
fn measurement_weights(channels: usize) -> R<Vec<f64>> {
    let weights = match channels {
        1 => vec![1.0],
        2 => vec![1.0, 1.0],
        3 => vec![1.0, 1.0, 0.0],
        4 => vec![1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        6 => vec![1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        other => vec![1.0; other],
    };
    Ok(weights)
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
    let weights = measurement_weights(channels)?;
    let indices: Vec<usize> = (0..channels).collect();
    let phases = interpolation_phases();
    let topology = crate::media_pipeline::active_topology(false);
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
    phases: &[[f64; OVERSAMPLE_WIDTH]; 4],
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
    if count > 0 {
        windows.push(sum / count as f64);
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

/// Group the tenth-of-a-second blocks into four-tenths-of-a-second gate
/// blocks. A trailing partial group is averaged over the blocks it holds.
fn group_blocks(combined: &[f64], group: usize) -> Vec<f64> {
    let mut groups = Vec::new();
    let mut chunk: Vec<f64> = Vec::with_capacity(group);
    for &mean_square in combined {
        chunk.push(mean_square);
        if chunk.len() == group {
            groups.push(chunk.iter().sum::<f64>() / group as f64);
            chunk.clear();
        }
    }
    if !chunk.is_empty() {
        groups.push(chunk.iter().sum::<f64>() / chunk.len() as f64);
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
///
/// The reconstruction reads the samples around each position, so the first and
/// last few positions see a shortened kernel and read low. That is a small
/// edge of a long programme and never the loudest place.
fn true_peaks(channel: &[f64], phases: &[[f64; OVERSAMPLE_WIDTH]; 4]) -> Vec<f64> {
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

/// Hold a true-peak ceiling on one interleaved soundtrack.
///
/// The detector reads the oversampled peak of every position and looks ahead,
/// so the gain closes before a peak reaches the output. The ceiling is the
/// largest oversampled peak the output may show, in decibels relative to full
/// scale.
pub fn limit_to_ceiling(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
    ceiling_db: f64,
    settings: &LimiterSettings,
) -> R<Vec<f64>> {
    validate_soundtrack(samples, channels, sample_rate)?;
    let ceiling = 10f64.powf(ceiling_db / 20.0);
    let indices: Vec<usize> = (0..channels).collect();
    let phases = interpolation_phases();
    let topology = crate::media_pipeline::active_topology(false);
    let (limited, _) = parallel_map(
        &topology,
        "audio-true-peak-limit",
        &indices,
        |&index| limit_channel(samples, channels, index, sample_rate, ceiling, &phases, settings),
    );
    Ok(interleave(limited, channels))
}

/// Hold a true-peak ceiling on one channel of an interleaved soundtrack.
fn limit_channel(
    samples: &[f64],
    channels: usize,
    index: usize,
    sample_rate: u32,
    ceiling: f64,
    phases: &[[f64; OVERSAMPLE_WIDTH]; 4],
    settings: &LimiterSettings,
) -> Vec<f64> {
    let frames = samples.len() / channels;
    let channel: Vec<f64> = (0..frames).map(|f| samples[f * channels + index]).collect();
    if frames == 0 {
        return channel;
    }
    let peaks = true_peaks(&channel, phases);
    let max_peak = peaks.iter().copied().fold(0.0f64, f64::max);
    if max_peak <= ceiling {
        return channel;
    }
    let rate = sample_rate as f64;
    let clamped_la_ms = settings.lookahead_ms.clamp(0.0, 1000.0);
    let lookahead = ((rate * clamped_la_ms / 1000.0).round() as usize).max(OVERSAMPLE_HALF);
    let attack = one_pole(settings.attack_ms.clamp(1e-4, 10_000.0), rate);
    let release = one_pole(settings.release_ms.clamp(1e-4, 60_000.0), rate);
    let guard_ceiling = ceiling * 0.9800;

    let envelope = window_peak(&peaks, OVERSAMPLE_HALF, lookahead);
    let sinc_env = window_peak(&peaks, OVERSAMPLE_HALF, OVERSAMPLE_HALF);
    let mut applied = if envelope[0] > guard_ceiling {
        guard_ceiling / envelope[0]
    } else {
        1.0
    };
    let mut out = Vec::with_capacity(frames);
    for (position, &value) in channel.iter().enumerate() {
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
        out.push(value * applied);
    }

    let post_max = true_peaks(&out, phases)
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    if post_max > ceiling * 0.988 {
        let trim = (ceiling * 0.985) / post_max;
        for v in &mut out {
            *v *= trim;
        }
    }
    out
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

/// Apply the dialogue compressor to one interleaved soundtrack.
pub fn compress(
    samples: &[f64],
    channels: usize,
    sample_rate: u32,
    settings: &CompressionSettings,
) -> R<Vec<f64>> {
    validate_soundtrack(samples, channels, sample_rate)?;
    let indices: Vec<usize> = (0..channels).collect();
    let topology = crate::media_pipeline::active_topology(false);
    let (compressed, _) = parallel_map(
        &topology,
        "audio-dialogue-compress",
        &indices,
        |&index| compress_channel(samples, channels, index, sample_rate, settings),
    );
    Ok(interleave(compressed, channels))
}

/// Apply the dialogue compressor to one channel of an interleaved soundtrack.
fn compress_channel(
    samples: &[f64],
    channels: usize,
    index: usize,
    sample_rate: u32,
    settings: &CompressionSettings,
) -> Vec<f64> {
    let frames = samples.len() / channels;
    let rate = sample_rate as f64;
    let attack = one_pole(settings.attack_ms.max(f64::EPSILON), rate);
    let release = one_pole(settings.release_ms.max(f64::EPSILON), rate);
    let makeup = 10f64.powf(settings.makeup_db / 20.0);
    let mut envelope = 0.0f64;
    let mut out = Vec::with_capacity(frames);
    for frame in 0..frames {
        let value = samples[frame * channels + index];
        let magnitude = value.abs();
        let coefficient = if magnitude > envelope { attack } else { release };
        envelope += coefficient * (magnitude - envelope);
        let level_db = if envelope > 0.0 {
            20.0 * envelope.log10()
        } else {
            f64::NEG_INFINITY
        };
        let gain = 10f64.powf(compression_gain_db(level_db, settings) / 20.0) * makeup;
        out.push(value * gain);
    }
    out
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
    let before = measure_soundtrack(samples, channels, sample_rate)?;
    let gain_db = match before.integrated {
        Some(loudness) => settings.target_lufs - loudness,
        None => 0.0,
    };
    let worked = match &settings.dialogue {
        Some(dialogue) => {
            let mut compression = dialogue.clone();
            compression.makeup_db = gain_db;
            compress(samples, channels, sample_rate, &compression)?
        }
        None => {
            let linear = 10f64.powf(gain_db / 20.0);
            samples.iter().map(|&value| value * linear).collect()
        }
    };
    let limited = limit_to_ceiling(
        &worked,
        channels,
        sample_rate,
        settings.ceiling_db,
        &LimiterSettings::default(),
    )?;
    let after = measure_soundtrack(&limited, channels, sample_rate)?;
    let report = NormalizationReport {
        measured_lufs: before.integrated,
        target_lufs: settings.target_lufs,
        applied_gain_db: gain_db,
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
        assert_eq!(
            measurement_weights(6).unwrap(),
            vec![1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT]
        );
        assert_eq!(measurement_weights(4).unwrap().len(), 4);
        assert_eq!(measurement_weights(8).unwrap().len(), 8);
    }

    #[test]
    fn a_uniform_programme_measures_its_own_loudness() {
        // A one kilohertz tone at a steady level: every block reads the same,
        // so the integrated loudness is that level and nothing is gated out.
        // Four seconds gives a whole number of gate blocks.
        let signal = tone(48000 * 4, 48000, 1000.0, 0.3);
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        let expected =
            loudness_of(k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.3f64.powi(2) / 2.0);
        let integrated = report.integrated.expect("a tone passes both gates");
        assert!(
            (integrated - expected).abs() < 0.1,
            "the integrated loudness reads {integrated}, expected {expected}"
        );
        assert_eq!(report.gated_blocks, report.blocks / 4);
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
        // Two loud seconds followed by near silence. The loud part fills a
        // whole number of gate blocks, the quiet blocks fall below the
        // absolute floor, and the transition transient is more than ten units
        // below the gated average, so the relative gate drops it too.
        let loud = tone(48000 * 2, 48000, 1000.0, 0.5);
        let quiet = vec![1e-4f64; 48000];
        let mut signal = loud;
        signal.extend_from_slice(&quiet);
        let report = measure_soundtrack(&signal, 1, 48000).unwrap();
        let integrated = report.integrated.expect("the loud part passes");
        let loud_only =
            loudness_of(k_weighting_magnitude(1000.0, 48000.0).powi(2) * 0.5f64.powi(2) / 2.0);
        assert!(
            (integrated - loud_only).abs() < 0.15,
            "the quiet tail moved the integrated loudness to {integrated}, \
             the loud part alone reads {loud_only}"
        );
        assert!(report.gated_blocks < report.blocks / 4);
    }

    #[test]
    fn the_relative_gate_drops_a_block_ten_loudbelow_below_the_average() {
        // A loud block and a much quieter block: the relative gate sits ten
        // units below the average of the survivors and drops the quiet one.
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
            (integrated - loud_only).abs() < 0.2,
            "the relative gate left the integrated loudness at {integrated}, \
             the loud part alone reads {loud_only}"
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
}