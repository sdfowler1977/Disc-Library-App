//! Owned soundtrack measurement, mastering and routing.
//!
//! A soundtrack is measured, brought to a target loudness, folded between
//! speaker arrangements and cleaned up without leaving this process. The
//! measurement follows the published recommendations: the K-weighting of
//! ITU-R BS.1770, the gating of EBU Tech 3341, the loudness range of EBU Tech
//! 3342 and the four-times oversampled peak of the true-peak method. Every
//! number is deterministic arithmetic over samples already held in memory:
//! no outside program, no hosted service and no random state.
//!
//! The parts are independent on purpose. A caller that only needs a
//! measurement calls [`measure`]. A caller that only needs a fold calls
//! [`downmix`]. A caller that needs a finished soundtrack calls [`master`],
//! which runs the whole chain and reports what it measured before and after.

use crate::disc::R;
use crate::media_pipeline::compute::{parallel_map, ComputeTopology};
use crate::media_pipeline::types::MemoryPolicy;

fn active_topology() -> ComputeTopology {
    let policy = match crate::memory_budget::shared_policy().mode {
        crate::memory_budget::ResourceMode::Standard => MemoryPolicy::Standard,
        crate::memory_budget::ResourceMode::Performance => MemoryPolicy::Performance,
        crate::memory_budget::ResourceMode::Yolo => MemoryPolicy::Yolo,
    };
    ComputeTopology::discover(policy, false)
}
use std::collections::VecDeque;
use std::io::Read;
use std::path::Path;

const PI: f64 = 3.141592653589793;
const TWO_PI: f64 = 6.283185307179586;

/// The weight a surround channel carries in a loudness measurement. The
/// recommendation prints 1.41 for these channels.
const SURROUND_WEIGHT: f64 = 1.41;

/// A centre is shared between two fronts at minus three decibels.
const HALF_POWER: f64 = 0.7071067811865476;

/// A low-frequency channel handed to a target without one of its own.
const LOW_FREQUENCY_LEVEL: f64 = 0.31622776601683794;

/// The constants of the high-frequency shelf of the loudness weighting.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The constants of the low-frequency removal of the loudness weighting.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The loudness offset the recommendation applies to every measurement.
const LOUDNESS_OFFSET: f64 = -0.691;

/// How many taps one interpolation phase carries on each side of centre.
const OVERSAMPLE_HALF: usize = 14;

/// The window shape used to keep the interpolation taps well behaved.
const OVERSAMPLE_WINDOW: f64 = 10.0;

/// The radius the interpolation window tapers over.
const OVERSAMPLE_RADIUS: f64 = 15.4;

/// The length of one loudness block, in tenths of a second.
const BLOCK_TENTHS: usize = 4;

/// The length of one short-term loudness window, in tenths of a second.
const SHORT_TERM_TENTHS: usize = 30;

/// The absolute gate of the measurement, in loudness units.
const ABSOLUTE_GATE: f64 = -70.0;

/// The relative gate sits this far below the gated average.
const RELATIVE_GATE_STEP: f64 = 10.0;

/// The look-ahead of the peak limiter, in milliseconds.
const LIMITER_LOOKAHEAD_MS: f64 = 5.0;

/// How fast the peak limiter closes on a peak, in milliseconds.
const LIMITER_ATTACK_MS: f64 = 1.0;

/// How fast the peak limiter lets go after a peak, in milliseconds.
const LIMITER_RELEASE_MS: f64 = 60.0;

/// The part one channel plays in a speaker arrangement.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelRole {
    Left,
    Right,
    Center,
    LowFrequency,
    LeftSurround,
    RightSurround,
    LeftSurroundBack,
    RightSurroundBack,
}

impl ChannelRole {
    /// The weight one channel of this part carries in a loudness measurement.
    ///
    /// The recommendation weighs the fronts and the centre the same and
    /// weighs a surround more heavily, because a surround carries less of the
    /// programme than a front does. The low-frequency channel carries no
    /// weight at all: it is not part of how loud a programme is.
    pub fn weight(self) -> f64 {
        match self {
            Self::LowFrequency => 0.0,
            Self::LeftSurround
            | Self::RightSurround
            | Self::LeftSurroundBack
            | Self::RightSurroundBack => SURROUND_WEIGHT,
            Self::Left | Self::Right | Self::Center => 1.0,
        }
    }

    /// The plain name of the part.
    pub fn label(self) -> &'static str {
        match self {
            Self::Left => "Left",
            Self::Right => "Right",
            Self::Center => "Centre",
            Self::LowFrequency => "Low frequency",
            Self::LeftSurround => "Left surround",
            Self::RightSurround => "Right surround",
            Self::LeftSurroundBack => "Left surround back",
            Self::RightSurroundBack => "Right surround back",
        }
    }
}

/// How many channels a soundtrack carries and the order they appear in.
///
/// The order is the one a disc and a broadcast file use: the two fronts, then
/// the centre, then the low-frequency channel, then the sides and finally the
/// backs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChannelLayout {
    pub channels: usize,
}

impl ChannelLayout {
    pub fn mono() -> Self {
        Self { channels: 1 }
    }
    pub fn stereo() -> Self {
        Self { channels: 2 }
    }
    pub fn surround_five() -> Self {
        Self { channels: 6 }
    }
    pub fn surround_seven() -> Self {
        Self { channels: 8 }
    }

    /// The arrangement of a soundtrack with this many channels.
    pub fn from_channels(channels: usize) -> Option<Self> {
        match channels {
            1..=8 => Some(Self { channels }),
            _ => None,
        }
    }

    /// The part every channel plays, in order.
    pub fn roles(self) -> Vec<ChannelRole> {
        (0..self.channels).map(|index| self.role(index)).collect()
    }

    /// The part one channel plays.
    pub fn role(self, index: usize) -> ChannelRole {
        match (self.channels, index) {
            (1, _) => ChannelRole::Center,
            (_, 0) => ChannelRole::Left,
            (_, 1) => ChannelRole::Right,
            (3, 2) | (5, 2) | (6, 2) | (8, 2) => ChannelRole::Center,
            (4, 2) => ChannelRole::LeftSurround,
            (4, 3) => ChannelRole::RightSurround,
            (5, 3) | (5, 4) => ChannelRole::LeftSurround,
            (6, 3) | (8, 3) => ChannelRole::LowFrequency,
            (6, 4) | (8, 4) => ChannelRole::LeftSurround,
            (6, 5) | (8, 5) => ChannelRole::RightSurround,
            (7, 3) => ChannelRole::LowFrequency,
            (7, 4) | (7, 5) => ChannelRole::LeftSurround,
            (7, 6) => ChannelRole::RightSurround,
            (8, 6) => ChannelRole::LeftSurroundBack,
            (8, 7) => ChannelRole::RightSurroundBack,
            _ => ChannelRole::Center,
        }
    }

    /// The weight one channel carries in a loudness measurement.
    pub fn weight(self, index: usize) -> f64 {
        self.role(index).weight()
    }

    /// The short label used in reports.
    pub fn label(self) -> &'static str {
        match self.channels {
            1 => "Mono",
            2 => "Stereo",
            3 => "Fronts and centre",
            4 => "Fronts and surrounds",
            5 => "Fronts, centre and surrounds",
            6 => "5.1",
            7 => "5.1 with a back centre",
            8 => "7.1",
            _ => "Unknown",
        }
    }
}

/// A soundtrack held as interleaved samples, scaled so full scale is 1.0.
///
/// A stage of the chain can hand back samples above 1.0 before the gain and
/// the limiter have had their turn, so a folded soundtrack is not guaranteed
/// to stay inside the range until it has been mastered.
#[derive(Debug, Clone, PartialEq)]
pub struct Soundtrack {
    pub sample_rate: u32,
    pub channels: usize,
    pub samples: Vec<f32>,
    pub language: [u8; 3],
    pub name: String,
}

impl Soundtrack {
    pub fn new(sample_rate: u32, channels: usize, samples: Vec<f32>) -> Self {
        Self {
            sample_rate: sample_rate.max(1),
            channels: channels.max(1),
            samples,
            language: *b"und",
            name: "Sound".into(),
        }
    }

    pub fn layout(&self) -> ChannelLayout {
        ChannelLayout {
            channels: self.channels,
        }
    }

    /// How many complete frames the soundtrack holds.
    pub fn frames(&self) -> usize {
        self.samples.len() / self.channels.max(1)
    }

    pub fn duration(&self) -> f64 {
        self.frames() as f64 / f64::from(self.sample_rate)
    }

    /// One channel taken out of the interleaved samples.
    pub fn channel(&self, index: usize) -> Vec<f32> {
        let stride = self.channels.max(1);
        let channel = index.min(stride - 1);
        (0..self.frames())
            .map(|frame| self.samples[frame * stride + channel])
            .collect()
    }

    /// A soundtrack built from one list of samples per channel.
    pub fn from_channels(sample_rate: u32, channels: Vec<Vec<f32>>) -> Self {
        let width = channels.len().max(1);
        let frames = channels.iter().map(Vec::len).min().unwrap_or(0);
        let mut samples = vec![0.0f32; frames * width];
        for (index, channel) in channels.iter().enumerate() {
            for frame in 0..frames.min(channel.len()) {
                samples[frame * width + index] = channel[frame];
            }
        }
        Self::new(sample_rate, width, samples)
    }
}

/// One second-order filter section held in direct form one.
#[derive(Debug, Clone)]
struct Section {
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

impl Section {
    fn new(b0: f64, b1: f64, b2: f64, a1: f64, a2: f64) -> Self {
        Self {
            b0,
            b1,
            b2,
            a1,
            a2,
            x1: 0.0,
            x2: 0.0,
            y1: 0.0,
            y2: 0.0,
        }
    }

    /// A two-pole high-pass at the given cutoff.
    fn high_pass(cutoff: f64, sample_rate: f64) -> Self {
        let angle = TWO_PI * cutoff / sample_rate;
        let cosine = angle.cos();
        let alpha = angle.sin() / (2.0 * HALF_POWER);
        let share = (1.0 + cosine) / 2.0;
        let scale = 1.0 + alpha;
        Self::new(
            share / scale,
            -2.0 * share / scale,
            share / scale,
            -2.0 * cosine / scale,
            (1.0 - alpha) / scale,
        )
    }

    /// A section that lifts or cuts a band around the cutoff.
    fn peaking(cutoff: f64, resonance: f64, gain: f64, sample_rate: f64) -> Self {
        let angle = TWO_PI * cutoff / sample_rate;
        let cosine = angle.cos();
        let alpha = angle.sin() / (2.0 * resonance);
        let shelf = 10f64.powf(gain / 40.0);
        let scale = 1.0 + alpha / shelf;
        Self::new(
            (1.0 + alpha * shelf) / scale,
            -2.0 * cosine / scale,
            (1.0 - alpha * shelf) / scale,
            -2.0 * cosine / scale,
            (1.0 - alpha / shelf) / scale,
        )
    }

    /// A narrow cut centred on the cutoff.
    fn notch(cutoff: f64, resonance: f64, sample_rate: f64) -> Self {
        let angle = TWO_PI * cutoff / sample_rate;
        let cosine = angle.cos();
        let alpha = angle.sin() / (2.0 * resonance);
        let scale = 1.0 + alpha;
        Self::new(
            1.0 / scale,
            -2.0 * cosine / scale,
            1.0 / scale,
            -2.0 * cosine / scale,
            (1.0 - alpha) / scale,
        )
    }

    fn process(&mut self, x: f64) -> f64 {
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The two pre-filters that give a programme its published loudness weighting.
///
/// The first lifts everything above about 1.7 kHz and the second removes
/// content below about 38 Hz, so a measurement follows how a programme is
/// heard rather than how much energy it carries. The coefficients are
/// computed from the published filter constants for the sample rate in use,
/// so a soundtrack measured at any rate is weighted the same way.
struct LoudnessWeighting {
    shelf: Section,
    rumble: Section,
}

impl LoudnessWeighting {
    fn new(sample_rate: u32) -> Self {
        let rate = f64::from(sample_rate);
        Self {
            shelf: shelf_section(SHELF_CUTOFF, SHELF_RESONANCE, SHELF_GAIN, rate),
            rumble: rumble_section(RUMBLE_CUTOFF, RUMBLE_RESONANCE, rate),
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        self.rumble.process(self.shelf.process(x))
    }
}

/// The high-frequency shelf, from the published filter constants.
fn shelf_section(cutoff: f64, resonance: f64, gain: f64, sample_rate: f64) -> Section {
    let tangent = (PI * cutoff / sample_rate).tan();
    let level = 10f64.powf(gain / 20.0);
    let root = level.sqrt();
    let share = tangent / resonance;
    let scale = 1.0 + share + tangent * tangent;
    Section::new(
        (level + root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - level) / scale,
        (level - root * share + tangent * tangent) / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    )
}

/// The low-frequency removal, from the published filter constants.
fn rumble_section(cutoff: f64, resonance: f64, sample_rate: f64) -> Section {
    let tangent = (PI * cutoff / sample_rate).tan();
    let share = tangent / resonance;
    let scale = 1.0 + share + tangent * tangent;
    Section::new(
        1.0 / scale,
        -2.0 / scale,
        1.0 / scale,
        2.0 * (tangent * tangent - 1.0) / scale,
        (1.0 - share + tangent * tangent) / scale,
    )
}

/// The zeroth-order modified Bessel function the interpolation window uses.
fn bessel_zero(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for step in 1..80 {
        term *= x * x / (4.0 * (step * step) as f64);
        sum += term;
    }
    sum
}

/// The four interpolation phases of a windowed interpolation kernel.
///
/// Each phase holds one quarter-sample position between two samples, so the
/// four together cover every position a codec can put a peak. The kernel is a
/// sinc shaped by a window so the taps stay finite. Measured against the
/// exact reconstruction of a unit sine, the worst case over the whole audible
/// band is under five hundredths of a decibel.
fn interpolation_phases() -> Vec<Vec<f64>> {
    let scale = bessel_zero(OVERSAMPLE_WINDOW);
    let width = 2 * OVERSAMPLE_HALF + 1;
    let mut phases = Vec::with_capacity(4);
    for phase in 0..4 {
        let mut row = Vec::with_capacity(width);
        for index in 0..width {
            let offset = OVERSAMPLE_HALF as f64 - index as f64;
            let argument = offset + phase as f64 / 4.0;
            let sinc = if argument == 0.0 {
                1.0
            } else {
                (PI * argument).sin() / (PI * argument)
            };
            let edge = (offset / OVERSAMPLE_RADIUS).abs().min(1.0);
            let window =
                bessel_zero(OVERSAMPLE_WINDOW * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
            row.push(sinc * window);
        }
        phases.push(row);
    }
    phases
}

/// A four-times oversampled peak measurement.
///
/// A sample peak only sees the samples themselves. Reconstructing the signal
/// between them and taking the largest value finds the peaks a codec can push
/// past full scale between two samples.
struct TruePeak {
    phases: Vec<Vec<f64>>,
    history: VecDeque<f64>,
    seen: usize,
}

impl TruePeak {
    fn new() -> Self {
        let phases = interpolation_phases();
        let width = phases[0].len();
        Self {
            phases,
            history: vec![0.0; width].into(),
            seen: 0,
        }
    }

    /// Add one sample and return the largest value the reconstruction shows.
    fn push(&mut self, x: f64) -> f64 {
        self.history.pop_front();
        self.history.push_back(x);
        self.seen += 1;
        // The first samples see a zero-padded history, which overshoots, so
        // the measurement starts once the window has settled.
        if self.seen <= OVERSAMPLE_HALF + 4 {
            return 0.0;
        }
        let mut peak = 0.0;
        for phase in &self.phases {
            let mut sum = 0.0;
            for (tap, value) in phase.iter().zip(self.history.iter()) {
                sum += tap * value;
            }
            let magnitude = sum.abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
        peak
    }
}

/// One channel's contribution to a measurement.
struct ChannelTrace {
    /// The mean square of the weighted signal in every tenth of a second.
    windows: Vec<f64>,
    peak: f64,
    true_peak: f64,
}

/// What a measurement of one soundtrack found.
#[derive(Debug, Clone, PartialEq)]
pub struct LoudnessReport {
    /// The gated average loudness of the programme, in loudness units.
    pub integrated: Option<f64>,
    /// The spread between the quiet and the loud parts of the programme.
    pub range: Option<f64>,
    /// The largest 400 ms loudness seen.
    pub max_momentary: Option<f64>,
    /// The largest three second loudness seen.
    pub max_short_term: Option<f64>,
    /// The largest oversampled peak, in decibels below full scale.
    pub max_true_peak: f64,
    /// The largest sample peak, in decibels below full scale.
    pub sample_peak: f64,
    /// The loudness the relative gate settled on.
    pub relative_gate: Option<f64>,
    /// How long the programme is.
    pub seconds: f64,
}

/// Measure one soundtrack.
///
/// The channels are measured at the same time on separate cores and the
/// results are put back together in order, so the answer does not depend on
/// how many cores the machine has.
pub fn measure(track: &Soundtrack) -> LoudnessReport {
    let layout = track.layout();
    let channels: Vec<usize> = (0..track.channels).collect();
    let topology = active_topology();
    let (traces, _) = parallel_map(&topology, "audio-measure", &channels, |&index| {
        measure_channel(&track.samples, track.channels, index, track.sample_rate)
    });
    combine(traces, layout, track)
}

fn measure_channel(
    samples: &[f32],
    channels: usize,
    index: usize,
    sample_rate: u32,
) -> ChannelTrace {
    let stride = channels.max(1);
    let frames = samples.len() / stride;
    let window = (sample_rate as usize / 10).max(1);
    let mut weighting = LoudnessWeighting::new(sample_rate);
    let mut peak_meter = TruePeak::new();
    let mut sum = 0.0;
    let mut held = 0;
    let mut windows: Vec<f64> = Vec::new();
    let mut peak = 0.0;
    let mut true_peak = 0.0;
    let mut offset = index;
    for _ in 0..frames {
        let value = f64::from(samples[offset]);
        offset += stride;
        let magnitude = value.abs();
        if magnitude > peak {
            peak = magnitude;
        }
        let oversampled = peak_meter.push(value);
        if oversampled > true_peak {
            true_peak = oversampled;
        }
        let weighted = weighting.process(value);
        sum += weighted * weighted;
        held += 1;
        if held == window {
            windows.push(sum / held as f64);
            sum = 0.0;
            held = 0;
        }
    }
    ChannelTrace {
        windows,
        peak,
        true_peak: true_peak.max(peak),
    }
}

/// Put the per-channel measurements back together in order.
fn combine(traces: Vec<ChannelTrace>, layout: ChannelLayout, track: &Soundtrack) -> LoudnessReport {
    let count = traces
        .iter()
        .map(|trace| trace.windows.len())
        .min()
        .unwrap_or(0);
    let mut steps = vec![0.0; count];
    for (index, trace) in traces.iter().enumerate() {
        let weight = layout.weight(index);
        for position in 0..count {
            steps[position] += weight * trace.windows[position];
        }
    }
    let mut sample_peak = 0.0;
    let mut true_peak = 0.0;
    for trace in &traces {
        if trace.peak > sample_peak {
            sample_peak = trace.peak;
        }
        if trace.true_peak > true_peak {
            true_peak = trace.true_peak;
        }
    }
    let mut report = LoudnessReport {
        integrated: None,
        range: None,
        max_momentary: None,
        max_short_term: None,
        max_true_peak: decibels(true_peak),
        sample_peak: decibels(sample_peak),
        relative_gate: None,
        seconds: track.duration(),
    };
    if count < BLOCK_TENTHS {
        return report;
    }
    // Every block is the average of four consecutive tenths of a second, and
    // the blocks step by one tenth, which is the overlap the recommendation
    // asks for.
    let prefix = prefix_sums(&steps);
    let energies = windowed(&steps, &prefix, BLOCK_TENTHS);
    let moments: Vec<f64> = energies.iter().map(|energy| loudness_of(*energy)).collect();
    report.max_momentary = highest(&moments);
    let short_energies = windowed(&steps, &prefix, SHORT_TERM_TENTHS);
    let short_moments: Vec<f64> = short_energies
        .iter()
        .map(|energy| loudness_of(*energy))
        .collect();
    report.max_short_term = highest(&short_moments);

    // The absolute gate removes what is too quiet to be part of a programme.
    let passed: Vec<usize> = (0..energies.len())
        .filter(|&index| moments[index] >= ABSOLUTE_GATE)
        .collect();
    if passed.is_empty() {
        return report;
    }
    let mean_energy =
        passed.iter().map(|&index| energies[index]).sum::<f64>() / passed.len() as f64;
    let relative = loudness_of(mean_energy) - RELATIVE_GATE_STEP;
    report.relative_gate = Some(relative);
    let kept: Vec<f64> = passed
        .iter()
        .filter(|&&index| moments[index] >= relative)
        .map(|&index| energies[index])
        .collect();
    if kept.is_empty() {
        return report;
    }
    let mean = kept.iter().sum::<f64>() / kept.len() as f64;
    report.integrated = Some(loudness_of(mean));
    // The range comes from the short-term loudness of the whole programme,
    // not only from the part the gate kept.
    let distribution: Vec<f64> = short_moments
        .iter()
        .copied()
        .filter(|value| *value >= ABSOLUTE_GATE)
        .collect();
    report.range = spread(&distribution);
    report
}

/// The running sums of a series, one longer than the series.
fn prefix_sums(values: &[f64]) -> Vec<f64> {
    let mut prefix = vec![0.0; values.len() + 1];
    for position in 0..values.len() {
        prefix[position + 1] = prefix[position] + values[position];
    }
    prefix
}

/// The mean of every sliding window of the given width.
fn windowed(values: &[f64], prefix: &[f64], width: usize) -> Vec<f64> {
    if values.len() < width {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(values.len() - width + 1);
    for position in width - 1..values.len() {
        let first = position + 1 - width;
        out.push((prefix[position + 1] - prefix[first]) / width as f64);
    }
    out
}

/// Turn a mean square into loudness units.
fn loudness_of(energy: f64) -> f64 {
    if energy > 0.0 {
        LOUDNESS_OFFSET + 10.0 * energy.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// The largest of a series, ignoring the values a silent passage produces.
fn highest(values: &[f64]) -> Option<f64> {
    let mut best: Option<f64> = None;
    for value in values {
        if value.is_finite() {
            best = Some(best.map_or(*value, |best| best.max(*value)));
        }
    }
    best
}

/// The spread between the tenth and the ninety-fifth percentile.
fn spread(values: &[f64]) -> Option<f64> {
    if values.len() < 2 {
        return None;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
    let low = percentile(&sorted, 0.10);
    let high = percentile(&sorted, 0.95);
    Some(high - low)
}

/// One percentile of a sorted series, with the value between two positions
/// taken as the straight line between them.
fn percentile(sorted: &[f64], fraction: f64) -> f64 {
    let position = fraction * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    if low == high {
        sorted[low]
    } else {
        sorted[low] * (high as f64 - position) + sorted[high] * (position - low as f64)
    }
}

/// Turn a linear amplitude into decibels below full scale.
fn decibels(value: f64) -> f64 {
    if value > 0.0 {
        20.0 * value.log10()
    } else {
        f64::NEG_INFINITY
    }
}

/// Where a soundtrack should end up.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DownmixTarget {
    /// Leave the arrangement alone.
    #[default]
    Source,
    Mono,
    Stereo,
    /// Fold into six channels.
    SurroundFive,
    /// Fold into eight channels.
    SurroundSeven,
}

/// What happens to a low-frequency channel when the target has none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LowFrequencyRouting {
    /// Leave it out.
    #[default]
    Drop,
    /// Hand it to the surrounds at minus ten decibels.
    ToSurround,
    /// Hand it to the fronts at minus ten decibels.
    ToFront,
}

/// The clean-up a soundtrack is given before it is mastered.
///
/// Every field is off until it is set, so the default leaves a soundtrack
/// exactly as it was.
#[derive(Debug, Clone, PartialEq)]
pub struct SpeechCleanup {
    /// A high-pass that removes subsonic content. Zero leaves it off.
    pub rumble_cutoff: f64,
    /// The frequency of the mains hum. Zero leaves it off.
    pub hum_frequency: f64,
    /// How many harmonics of the hum are removed along with it.
    pub hum_harmonics: usize,
    /// How narrow the hum cut is.
    pub hum_resonance: f64,
    /// The band speech is lifted in. Zero leaves it off.
    pub presence_frequency: f64,
    /// How much the speech band is lifted, in decibels.
    pub presence_gain: f64,
    /// A sample further than this from its neighbours is a click. Zero leaves it off.
    pub click_threshold: f64,
    /// The level below which a soundtrack is held down. Zero leaves it off.
    pub gate_threshold: f64,
    /// How many times deeper the gate pushes below its threshold.
    pub gate_ratio: f64,
    /// How fast the gate closes, in milliseconds.
    pub gate_attack_ms: f64,
    /// How fast the gate opens, in milliseconds.
    pub gate_release_ms: f64,
}

impl Default for SpeechCleanup {
    fn default() -> Self {
        Self {
            rumble_cutoff: 0.0,
            hum_frequency: 0.0,
            hum_harmonics: 2,
            hum_resonance: 20.0,
            presence_frequency: 0.0,
            presence_gain: 0.0,
            click_threshold: 0.0,
            gate_threshold: 0.0,
            gate_ratio: 2.0,
            gate_attack_ms: 5.0,
            gate_release_ms: 120.0,
        }
    }
}

impl SpeechCleanup {
    /// Whether any part of the clean-up is switched on.
    pub fn active(&self) -> bool {
        self.rumble_cutoff > 0.0
            || self.hum_frequency > 0.0
            || (self.presence_frequency > 0.0 && self.presence_gain != 0.0)
            || self.click_threshold > 0.0
            || self.gate_threshold > 0.0
    }
}

/// What one mastering pass should do.
#[derive(Debug, Clone)]
pub struct MasteringRequest {
    /// The loudness the programme should end up at.
    pub target_loudness: f64,
    /// The peak the finished soundtrack is held to.
    pub peak_ceiling: f64,
    /// Whether the peak ceiling is held with a look-ahead limiter.
    pub limit: bool,
    /// The clean-up applied before the gain.
    pub cleanup: SpeechCleanup,
    /// The arrangement the soundtrack ends up in.
    pub target: DownmixTarget,
    /// What happens to a low-frequency channel of a fold.
    pub low_frequency: LowFrequencyRouting,
}

impl Default for MasteringRequest {
    fn default() -> Self {
        Self {
            target_loudness: -23.0,
            peak_ceiling: -1.0,
            limit: true,
            cleanup: SpeechCleanup::default(),
            target: DownmixTarget::Source,
            low_frequency: LowFrequencyRouting::default(),
        }
    }
}

/// What a mastering pass measured before and after.
#[derive(Debug, Clone, PartialEq)]
pub struct MasteringReport {
    /// What the measurement found in the soundtrack it was given.
    pub before: LoudnessReport,
    /// What the measurement finds in the finished soundtrack.
    pub after: LoudnessReport,
    /// The gain the chain applied, in decibels.
    pub gain: f64,
    /// Whether the peak ceiling had to be held.
    pub limited: bool,
}

/// Measure, fold, clean up and bring a soundtrack to a target loudness.
///
/// The order is fixed. The clean-up runs first so the filters see the
/// programme as it arrived, the fold follows, the gain is then worked out from
/// the folded programme, and finally the peak ceiling is held. The finished
/// soundtrack is measured again, so the report describes what was actually
/// delivered rather than what was asked for.
pub fn master(track: &Soundtrack, request: &MasteringRequest) -> R<(Soundtrack, MasteringReport)> {
    if track.frames() == 0 {
        return Err("The soundtrack holds no samples".into());
    }
    let before = measure(track);
    let cleaned = if request.cleanup.active() {
        clean_up(track, &request.cleanup)
    } else {
        track.clone()
    };
    let folded = downmix(&cleaned, request.target, request.low_frequency);
    let folded_measurement = measure(&folded);
    let target = folded_measurement
        .integrated
        .ok_or("The soundtrack is too quiet to measure")?;
    let gain = request.target_loudness - target;
    let (samples, limited) = apply_gain(&folded, gain, request);
    let finished = Soundtrack::new(folded.sample_rate, folded.channels, samples);
    let after = measure(&finished);
    Ok((
        finished,
        MasteringReport {
            before,
            after,
            gain,
            limited,
        },
    ))
}

/// Fold a soundtrack into another speaker arrangement.
///
/// The arrangement a channel ends up in is fixed by the part it plays: a
/// front stays a front, a centre is shared between the two fronts at minus
/// three decibels, a surround is shared between the two surrounds at minus
/// three decibels and a back is folded into the side beside it at minus three
/// decibels. A low-frequency channel is left out of a fold unless the target
/// has one of its own or a routing was asked for.
pub fn downmix(
    track: &Soundtrack,
    target: DownmixTarget,
    low_frequency: LowFrequencyRouting,
) -> Soundtrack {
    let width = match target {
        DownmixTarget::Source => track.channels,
        DownmixTarget::Mono => 1,
        DownmixTarget::Stereo => 2,
        DownmixTarget::SurroundFive => 6,
        DownmixTarget::SurroundSeven => 8,
    };
    fold_to_channels(track, width, low_frequency)
}

/// Fold a soundtrack into an arrangement of the given width.
pub fn fold_to_channels(
    track: &Soundtrack,
    channels: usize,
    low_frequency: LowFrequencyRouting,
) -> Soundtrack {
    if channels == 0 {
        return track.clone();
    }
    if channels == track.channels && low_frequency == LowFrequencyRouting::Drop {
        return track.clone();
    }
    let source = ChannelLayout {
        channels: track.channels,
    };
    let destination = ChannelLayout { channels };
    let matrix = fold_matrix(source, destination, low_frequency);
    let frames = track.frames();
    let mut samples = vec![0.0f32; frames * channels];
    for frame in 0..frames {
        for (channel, taps) in matrix.iter().enumerate() {
            let mut sum = 0.0;
            for &(index, weight) in taps {
                sum += weight * f64::from(track.samples[frame * track.channels + index]);
            }
            samples[frame * channels + channel] = sum as f32;
        }
    }
    Soundtrack::new(track.sample_rate, channels, samples)
}

/// Which source channels feed one target channel, and by how much.
fn fold_matrix(
    source: ChannelLayout,
    destination: ChannelLayout,
    low_frequency: LowFrequencyRouting,
) -> Vec<Vec<(usize, f64)>> {
    let mut matrix: Vec<Vec<(usize, f64)>> =
        (0..destination.channels).map(|_| Vec::new()).collect();
    for (index, role) in source.roles().into_iter().enumerate() {
        for (channel, target) in destination.roles().into_iter().enumerate() {
            let weight = match (target, role) {
                (ChannelRole::Left, ChannelRole::Left) => 1.0,
                (ChannelRole::Left, ChannelRole::Center) => HALF_POWER,
                (ChannelRole::Left, ChannelRole::LeftSurround) => HALF_POWER,
                (ChannelRole::Left, ChannelRole::LeftSurroundBack) => HALF_POWER,
                (ChannelRole::Right, ChannelRole::Right) => 1.0,
                (ChannelRole::Right, ChannelRole::Center) => HALF_POWER,
                (ChannelRole::Right, ChannelRole::RightSurround) => HALF_POWER,
                (ChannelRole::Right, ChannelRole::RightSurroundBack) => HALF_POWER,
                (ChannelRole::Center, ChannelRole::Center) => 1.0,
                (ChannelRole::LowFrequency, ChannelRole::LowFrequency) => 1.0,
                (ChannelRole::LeftSurround, ChannelRole::LeftSurround) => 1.0,
                (ChannelRole::LeftSurround, ChannelRole::LeftSurroundBack) => HALF_POWER,
                (ChannelRole::RightSurround, ChannelRole::RightSurround) => 1.0,
                (ChannelRole::RightSurround, ChannelRole::RightSurroundBack) => HALF_POWER,
                _ => 0.0,
            };
            if weight != 0.0 {
                matrix[channel].push((index, weight));
            }
        }
    }
    // A mono fold takes the centre and the surrounds down further, so a
    // dual-mono soundtrack comes through intact.
    if destination.channels == 1 {
        matrix[0] = source
            .roles()
            .into_iter()
            .enumerate()
            .filter_map(|(index, role)| {
                let weight = match role {
                    ChannelRole::Left | ChannelRole::Right => 0.5,
                    ChannelRole::Center => 0.35355339059327373,
                    ChannelRole::LeftSurround | ChannelRole::RightSurround => 0.25,
                    ChannelRole::LeftSurroundBack | ChannelRole::RightSurroundBack => 0.25,
                    ChannelRole::LowFrequency => 0.0,
                };
                (weight != 0.0).then_some((index, weight))
            })
            .collect();
    }
    // A low-frequency channel with nowhere to go is handed over at minus ten
    // decibels when a routing was asked for.
    if low_frequency != LowFrequencyRouting::Drop {
        let has_own = destination.roles().contains(&ChannelRole::LowFrequency);
        if !has_own {
            for (index, role) in source.roles().into_iter().enumerate() {
                if role != ChannelRole::LowFrequency {
                    continue;
                }
                for channel in 0..destination.channels {
                    let wanted = match low_frequency {
                        LowFrequencyRouting::ToSurround => matches!(
                            destination.role(channel),
                            ChannelRole::LeftSurround
                                | ChannelRole::RightSurround
                                | ChannelRole::LeftSurroundBack
                                | ChannelRole::RightSurroundBack
                        ),
                        LowFrequencyRouting::ToFront => {
                            matches!(destination.role(channel), ChannelRole::Left | ChannelRole::Right)
                        }
                        LowFrequencyRouting::Drop => false,
                    };
                    if wanted {
                        matrix[channel].push((index, LOW_FREQUENCY_LEVEL));
                    }
                }
            }
        }
    }
    matrix
}

/// Apply a gain and, when asked, hold a peak ceiling.
fn apply_gain(track: &Soundtrack, gain_db: f64, request: &MasteringRequest) -> (Vec<f32>, bool) {
    let linear = 10f64.powf(gain_db / 20.0);
    if !request.limit {
        return (
            track
                .samples
                .iter()
                .map(|value| (f64::from(*value) * linear) as f32)
                .collect(),
            false,
        );
    }
    let ceiling = 10f64.powf(request.peak_ceiling / 20.0);
    let channels: Vec<usize> = (0..track.channels).collect();
    let topology = active_topology();
    let (limited, _) = parallel_map(&topology, "audio-limit", &channels, |&index| {
        limit_channel(track, index, track.sample_rate, linear, ceiling)
    });
    let mut samples = vec![0.0f32; track.samples.len()];
    let mut engaged = false;
    for (channel, (values, was)) in limited.into_iter().enumerate() {
        engaged |= was;
        for (frame, value) in values.iter().enumerate() {
            samples[frame * track.channels + channel] = *value;
        }
    }
    (samples, engaged)
}

/// Hold a peak ceiling with a look-ahead true-peak brickwall limiter on one channel.
fn limit_channel(
    track: &Soundtrack,
    index: usize,
    sample_rate: u32,
    linear: f64,
    ceiling: f64,
) -> (Vec<f32>, bool) {
    let frames = track.frames();
    if frames == 0 {
        return (Vec::new(), false);
    }
    let channel: Vec<f64> = (0..frames)
        .map(|f| f64::from(track.samples[f * track.channels + index]) * linear)
        .collect();
    let phases = interpolation_phases();
    let peaks = channel_true_peaks(&channel, &phases);
    let max_peak = peaks.iter().copied().fold(0.0f64, f64::max);
    if max_peak <= ceiling {
        return (
            channel
                .into_iter()
                .map(|v| v.clamp(-1.0, 1.0) as f32)
                .collect(),
            false,
        );
    }
    let rate = f64::from(sample_rate);
    let lookahead = ((rate * LIMITER_LOOKAHEAD_MS / 1000.0).round() as usize).max(OVERSAMPLE_HALF);
    let attack = one_pole(LIMITER_ATTACK_MS, rate);
    let release = one_pole(LIMITER_RELEASE_MS, rate);
    let guard_ceiling = ceiling * 0.9800;

    let envelope = sliding_window_peak(&peaks, OVERSAMPLE_HALF, lookahead);
    let sinc_env = sliding_window_peak(&peaks, OVERSAMPLE_HALF, OVERSAMPLE_HALF);
    let mut applied = if envelope[0] > guard_ceiling {
        guard_ceiling / envelope[0]
    } else {
        1.0
    };
    let mut out_f64 = Vec::with_capacity(frames);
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
        out_f64.push(value * applied);
    }

    let post_max = channel_true_peaks(&out_f64, &phases)
        .iter()
        .copied()
        .fold(0.0f64, f64::max);
    if post_max > ceiling * 0.988 {
        let trim = (ceiling * 0.985) / post_max;
        for v in &mut out_f64 {
            *v *= trim;
        }
    }

    let out: Vec<f32> = out_f64
        .into_iter()
        .map(|v| v.clamp(-1.0, 1.0) as f32)
        .collect();
    (out, true)
}

fn channel_true_peaks(channel: &[f64], phases: &[Vec<f64>]) -> Vec<f64> {
    let n = channel.len();
    let mut out = vec![0.0f64; n];
    for (position, slot) in out.iter_mut().enumerate() {
        let mut peak = channel[position].abs();
        for phase in phases {
            let mut sum = 0.0f64;
            for (tap_idx, &tap) in phase.iter().enumerate() {
                let src = position as isize + tap_idx as isize - OVERSAMPLE_HALF as isize;
                if src >= 0 && (src as usize) < n {
                    sum += tap * channel[src as usize];
                }
            }
            let mag = sum.abs();
            if mag > peak {
                peak = mag;
            }
        }
        *slot = peak;
    }
    out
}

fn sliding_window_peak(values: &[f64], behind: usize, ahead: usize) -> Vec<f64> {
    let n = values.len();
    let mut out = vec![0.0f64; n];
    if n == 0 {
        return out;
    }
    let mut window: VecDeque<usize> = VecDeque::new();
    let mut filled = 0usize;
    for position in 0..n {
        let limit = (position + ahead).min(n - 1);
        while filled <= limit {
            while window
                .back()
                .is_some_and(|&back| values[back] <= values[filled])
            {
                window.pop_back();
            }
            window.push_back(filled);
            filled += 1;
        }
        let min_keep = position.saturating_sub(behind);
        while window.front().is_some_and(|&front| front < min_keep) {
            window.pop_front();
        }
        if let Some(&front) = window.front() {
            out[position] = values[front];
        }
    }
    out
}

/// The coefficient of a one-pole smoother that settles in the given time.
fn one_pole(time_ms: f64, rate: f64) -> f64 {
    1.0 - (-1.0 / (time_ms * rate / 1000.0)).exp()
}

/// Clean one soundtrack up, channel by channel.
fn clean_up(track: &Soundtrack, settings: &SpeechCleanup) -> Soundtrack {
    let channels: Vec<usize> = (0..track.channels).collect();
    let topology = active_topology();
    let (cleaned, _) = parallel_map(&topology, "audio-clean", &channels, |&index| {
        clean_channel(&track.channel(index), track.sample_rate, settings)
    });
    Soundtrack::from_channels(track.sample_rate, cleaned)
}

fn clean_channel(samples: &[f32], sample_rate: u32, settings: &SpeechCleanup) -> Vec<f32> {
    let rate = f64::from(sample_rate);
    let mut rumble = (settings.rumble_cutoff > 0.0)
        .then(|| Section::high_pass(settings.rumble_cutoff, rate));
    let mut hum = None;
    if settings.hum_frequency > 0.0 {
        let mut sections = Vec::new();
        for harmonic in 1..=settings.hum_harmonics.max(1) {
            let frequency = settings.hum_frequency * harmonic as f64;
            if frequency < rate / 2.0 {
                sections.push(Section::notch(
                    frequency,
                    settings.hum_resonance.max(0.1),
                    rate,
                ));
            }
        }
        hum = (!sections.is_empty()).then_some(sections);
    }
    let mut presence = (settings.presence_frequency > 0.0 && settings.presence_gain != 0.0)
        .then(|| Section::peaking(settings.presence_frequency, 1.0, settings.presence_gain, rate));
    let mut gate = (settings.gate_threshold > 0.0).then(|| Gate::new(settings, rate));
    let mut out: Vec<f32> = samples.to_vec();
    if settings.click_threshold > 0.0 {
        de_click(&mut out, settings.click_threshold);
    }
    for value in out.iter_mut() {
        let mut sample = f64::from(*value);
        if let Some(section) = rumble.as_mut() {
            sample = section.process(sample);
        }
        if let Some(sections) = hum.as_mut() {
            for section in sections.iter_mut() {
                sample = section.process(sample);
            }
        }
        if let Some(section) = presence.as_mut() {
            sample = section.process(sample);
        }
        if let Some(gate) = gate.as_mut() {
            sample = gate.process(sample);
        }
        *value = sample as f32;
    }
    out
}

/// Replace a sample that jumps away from its neighbours.
///
/// A click shows up as a sample that differs from the middle of the two
/// samples before it by more than the threshold. The replacement is that
/// middle, which leaves the waveform around it alone.
fn de_click(samples: &mut [f32], threshold: f64) {
    let mut before = [0.0f64; 2];
    for value in samples.iter_mut() {
        let current = f64::from(*value);
        let expected = (before[0] + before[1]) / 2.0;
        let replacement = if (current - expected).abs() > threshold {
            expected
        } else {
            current
        };
        *value = replacement as f32;
        before[1] = before[0];
        before[0] = replacement;
    }
}

/// A downward expander that holds a quiet passage down.
struct Gate {
    threshold: f64,
    ratio: f64,
    attack: f64,
    release: f64,
    envelope: f64,
    gain: f64,
}

impl Gate {
    fn new(settings: &SpeechCleanup, rate: f64) -> Self {
        Self {
            threshold: settings.gate_threshold,
            ratio: settings.gate_ratio.max(1.0),
            attack: one_pole(settings.gate_attack_ms.max(0.1), rate),
            release: one_pole(settings.gate_release_ms.max(0.1), rate),
            envelope: 0.0,
            gain: 1.0,
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        let magnitude = x.abs();
        let coefficient = if magnitude > self.envelope {
            self.attack
        } else {
            self.release
        };
        self.envelope += coefficient * (magnitude - self.envelope);
        let level = decibels(self.envelope);
        let threshold = decibels(self.threshold);
        // Above the threshold the gain is unity. Below it, every decibel the
        // input sits under the threshold is multiplied by the ratio, so a
        // quiet passage falls away instead of being lifted towards it.
        let gain_db = if level < threshold {
            (level - threshold) * (self.ratio - 1.0)
        } else {
            0.0
        };
        let wanted = 10f64.powf(gain_db / 20.0);
        self.gain += self.release * (wanted - self.gain);
        x * self.gain
    }
}

/// What a soundtrack is used for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum TrackRole {
    /// The programme itself.
    #[default]
    Main,
    /// A spoken-over track, such as a commentary.
    Commentary,
    /// A track spoken for a listener who cannot see the picture.
    Descriptive,
    /// Any other track, such as a second language.
    Alternate,
}

impl TrackRole {
    /// The order the roles are preferred in when nothing matches exactly.
    fn rank(self) -> u8 {
        match self {
            Self::Main => 0,
            Self::Commentary => 1,
            Self::Descriptive => 2,
            Self::Alternate => 3,
        }
    }
}

/// One audio track with the labels a container carries for it.
#[derive(Debug, Clone)]
pub struct AudioTrack {
    pub language: String,
    pub role: TrackRole,
    pub soundtrack: Soundtrack,
}

/// Which track a job should use.
#[derive(Debug, Clone, Default)]
pub struct TrackRequest {
    pub language: Option<String>,
    pub role: TrackRole,
}

/// Pick the track that matches a request, or nothing when there are none.
///
/// The order of the tracks in the container decides ties, so the same
/// container always gives the same answer. A track that matches both the
/// language and the role wins. After that a matching language beats a matching
/// role, and the roles are preferred main, commentary, descriptive, then any.
pub fn select(tracks: &[AudioTrack], request: &TrackRequest) -> Option<usize> {
    let wanted = request.language.as_deref().map(normalise_language);
    let mut best: Option<(u8, usize)> = None;
    for (index, track) in tracks.iter().enumerate() {
        let language = wanted
            .as_deref()
            .is_some_and(|want| same_language(want, &normalise_language(&track.language)));
        let role = track.role == request.role;
        let rank = match (language, role) {
            (true, true) => 0,
            (true, false) => 1 + track.role.rank(),
            (false, true) => 5 + track.role.rank(),
            (false, false) => 9 + track.role.rank(),
        };
        let better = match best {
            None => true,
            Some((best_rank, _)) => rank < best_rank,
        };
        if better {
            best = Some((rank, index));
        }
    }
    best.map(|(_, index)| index)
}

/// Put a language label into the form it is compared in.
fn normalise_language(language: &str) -> String {
    language.trim().to_ascii_lowercase()
}

/// Whether two language labels name the same language.
///
/// A container may label a track with the two-letter form or the
/// three-letter form, so both are accepted for the same language.
fn same_language(left: &str, right: &str) -> bool {
    if left == right {
        return true;
    }
    const PAIRS: [(&str, &str); 24] = [
        ("en", "eng"),
        ("fr", "fra"),
        ("de", "deu"),
        ("es", "spa"),
        ("it", "ita"),
        ("pt", "por"),
        ("nl", "nld"),
        ("ru", "rus"),
        ("ja", "jpn"),
        ("zh", "zho"),
        ("ko", "kor"),
        ("ar", "ara"),
        ("hi", "hin"),
        ("sv", "swe"),
        ("da", "dan"),
        ("no", "nor"),
        ("fi", "fin"),
        ("pl", "pol"),
        ("tr", "tur"),
        ("el", "ell"),
        ("cs", "ces"),
        ("hu", "hun"),
        ("th", "tha"),
        ("vi", "vie"),
    ];
    PAIRS
        .iter()
        .any(|(a, b)| (left == *a && right == *b) || (left == *b && right == *a))
}

/// How several tracks are combined into one.
#[derive(Debug, Clone)]
pub struct MixRequest {
    /// The gain applied to the main track, in decibels.
    pub main_gain_db: f64,
    /// The gain applied to every secondary track, in decibels.
    pub secondary_gain_db: f64,
    /// How far a secondary track is held down while the main track is
    /// active, in decibels.
    pub duck_depth_db: f64,
    /// The level above which the main track counts as active.
    pub duck_threshold: f64,
}

impl Default for MixRequest {
    fn default() -> Self {
        Self {
            main_gain_db: 0.0,
            secondary_gain_db: -3.0,
            duck_depth_db: -12.0,
            duck_threshold: 0.02,
        }
    }
}

/// Combine a main track with the secondary tracks that belong to it.
///
/// The first index is the main track and every later index is folded under
/// it. A secondary track is held down while the main track is active and
/// comes back up in the gaps, so a commentary does not fight the programme.
/// A secondary track in another arrangement is folded into the main one
/// first.
pub fn mix(tracks: &[AudioTrack], indices: &[usize], request: &MixRequest) -> R<Soundtrack> {
    let main = *indices.first().ok_or("A mix needs a main track")?;
    let main_track = tracks.get(main).ok_or("The main track is not in the set")?;
    let channels = main_track.soundtrack.channels;
    let rate = main_track.soundtrack.sample_rate;
    let frames = main_track.soundtrack.frames();
    let main_gain = 10f64.powf(request.main_gain_db / 20.0);
    let secondary_gain = 10f64.powf(request.secondary_gain_db / 20.0);
    let duck = 10f64.powf(request.duck_depth_db / 20.0);
    let rate_f = f64::from(rate);
    let attack = one_pole(5.0, rate_f);
    let release = one_pole(200.0, rate_f);
    let secondaries: Vec<(Vec<f32>, usize)> = indices
        .iter()
        .skip(1)
        .filter_map(|&index| tracks.get(index))
        .map(|track| {
            let folded = fold_to_channels(&track.soundtrack, channels, LowFrequencyRouting::Drop);
            (folded.samples.clone(), folded.frames())
        })
        .collect();
    let mut samples = vec![0.0f32; frames * channels];
    let mut envelope = 0.0f64;
    let mut ducking = 1.0f64;
    for frame in 0..frames {
        let mut level = 0.0f64;
        for channel in 0..channels {
            let value = f64::from(main_track.soundtrack.samples[frame * channels + channel]).abs();
            if value > level {
                level = value;
            }
        }
        let coefficient = if level > envelope { attack } else { release };
        envelope += coefficient * (level - envelope);
        let wanted = if envelope > request.duck_threshold {
            duck
        } else {
            1.0
        };
        let smoothing = if wanted < ducking { attack } else { release };
        ducking += smoothing * (wanted - ducking);
        for channel in 0..channels {
            let mut sample = f64::from(main_track.soundtrack.samples[frame * channels + channel])
                * main_gain;
            for (secondary, length) in &secondaries {
                if frame < *length {
                    sample += f64::from(secondary[frame * channels + channel]) * secondary_gain
                        * ducking;
                }
            }
            samples[frame * channels + channel] = sample as f32;
        }
    }
    Ok(Soundtrack::new(rate, channels, samples))
}

/// The sample encoding a wave file uses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WaveFormat {
    Pcm16,
    Pcm24,
    Pcm32,
    Float32,
}

impl WaveFormat {
    /// The number of bits one sample occupies.
    fn bits(self) -> u16 {
        match self {
            Self::Pcm16 => 16,
            Self::Pcm24 => 24,
            Self::Pcm32 => 32,
            Self::Float32 => 32,
        }
    }

    /// The number of bytes one sample occupies.
    fn stride(self) -> usize {
        (self.bits() as usize + 7) / 8
    }
}

/// The encoding a wave header names for a format.
fn format_code(format: WaveFormat, extended: bool) -> u16 {
    if !extended {
        return match format {
            WaveFormat::Pcm16 | WaveFormat::Pcm24 | WaveFormat::Pcm32 => 1,
            WaveFormat::Float32 => 3,
        };
    }
    match format {
        WaveFormat::Pcm16 => 1,
        WaveFormat::Pcm24 | WaveFormat::Pcm32 => 0xfffe,
        WaveFormat::Float32 => 3,
    }
}

/// The speaker positions a wave header names for an arrangement.
fn channel_mask(channels: usize) -> u32 {
    match channels {
        1 => 0x4,
        2 => 0x3,
        6 => 0x3f,
        8 => 0x63f,
        _ => 0,
    }
}

/// Read a wave file.
pub fn read_wave(path: &Path) -> R<Soundtrack> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut reader = std::io::Cursor::new(bytes.as_slice());
    let mut header = [0u8; 12];
    take(&mut reader, &mut header)?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err("The file is not a wave file".into());
    }
    let mut format: Option<(u16, usize, u32, u16)> = None;
    let mut sound: Option<Vec<u8>> = None;
    loop {
        let mut chunk = [0u8; 8];
        if reader.read_exact(&mut chunk).is_err() {
            break;
        }
        let size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
        let mut body = vec![0u8; size];
        take(&mut reader, &mut body)?;
        match &chunk[0..4] {
            b"fmt " => format = Some(parse_format(&body)?),
            b"data" => sound = Some(body),
            _ => {}
        }
        if size % 2 == 1 {
            let mut pad = [0u8; 1];
            let _ = reader.read_exact(&mut pad);
        }
    }
    let (code, channels, rate, bits) = format.ok_or("The wave file carries no format")?;
    let body = sound.ok_or("The wave file carries no sound")?;
    decode_samples(&body, channels, rate, bits, code)
}

fn take(reader: &mut impl Read, buffer: &mut [u8]) -> R<()> {
    reader
        .read_exact(buffer)
        .map_err(|error| format!("The wave file is truncated: {error}"))
}

/// Read the format chunk of a wave file.
fn parse_format(body: &[u8]) -> R<(u16, usize, u32, u16)> {
    if body.len() < 16 {
        return Err("The format chunk is too short".into());
    }
    let code = u16::from_le_bytes([body[0], body[1]]);
    let channels = u16::from_le_bytes([body[2], body[3]]) as usize;
    let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    let bits = u16::from_le_bytes([body[14], body[15]]);
    // An extended header names the real encoding inside the extension.
    if code == 0xfffe && body.len() >= 26 {
        let inner = u16::from_le_bytes([body[24], body[25]]);
        return Ok((inner, channels, rate, bits));
    }
    Ok((code, channels, rate, bits))
}

/// Turn the bytes of a wave file into samples.
fn decode_samples(body: &[u8], channels: usize, rate: u32, bits: u16, code: u16) -> R<Soundtrack> {
    if channels == 0 {
        return Err("The wave file carries no channels".into());
    }
    let stride = match (code, bits) {
        (1, 8) => 1,
        (1, 16) => 2,
        (1, 24) => 3,
        (1, 32) => 4,
        (3, 32) => 4,
        (3, 64) => 8,
        _ => {
            return Err(format!(
                "The wave file holds an encoding this module does not read: {code}/{bits}"
            ))
        }
    };
    let frames = body.len() / (stride * channels);
    let mut samples = vec![0.0f32; frames * channels];
    for frame in 0..frames {
        for channel in 0..channels {
            let at = (frame * channels + channel) * stride;
            samples[frame * channels + channel] = match (code, bits) {
                (1, 8) => (f32::from(body[at]) - 128.0) / 128.0,
                (1, 16) => f32::from(i16::from_le_bytes([body[at], body[at + 1]])) / 32768.0,
                (1, 24) => {
                    let raw = u32::from_le_bytes([body[at], body[at + 1], body[at + 2], 0]);
                    let value = if raw & 0x80_0000 != 0 {
                        (raw | 0xFF00_0000) as i32
                    } else {
                        raw as i32
                    };
                    value as f32 / 8388608.0
                }
                (1, 32) => i32::from_le_bytes([
                    body[at],
                    body[at + 1],
                    body[at + 2],
                    body[at + 3],
                ]) as f32
                    / 2147483648.0,
                (3, 32) => f32::from_le_bytes([body[at], body[at + 1], body[at + 2], body[at + 3]]),
                (3, 64) => f64::from_le_bytes([
                    body[at],
                    body[at + 1],
                    body[at + 2],
                    body[at + 3],
                    body[at + 4],
                    body[at + 5],
                    body[at + 6],
                    body[at + 7],
                ]) as f32,
                _ => 0.0,
            };
        }
    }
    Ok(Soundtrack::new(rate, channels, samples))
}

/// Write a wave file.
pub fn write_wave(path: &Path, track: &Soundtrack, format: WaveFormat) -> R<()> {
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav") || ext.eq_ignore_ascii_case("wave"))
    {
        return Err("Wave output requires a .wav destination".into());
    }
    let frames = track.frames();
    let stride = format.stride();
    let body_len = frames * track.channels * stride;
    let extended = track.channels > 2;
    let code = format_code(format, extended);
    let inner_code = format_code(format, false);
    let format_len = if extended { 40 } else { 18 };
    let mut out = Vec::with_capacity(12 + 8 + format_len + 8 + body_len);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&((4 + 8 + format_len + 8 + body_len) as u32).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&(format_len as u32).to_le_bytes());
    out.extend_from_slice(&code.to_le_bytes());
    out.extend_from_slice(&(track.channels as u16).to_le_bytes());
    out.extend_from_slice(&track.sample_rate.to_le_bytes());
    let byte_rate = u64::from(track.sample_rate) * track.channels as u64 * stride as u64;
    out.extend_from_slice(&(byte_rate.min(u32::MAX as u64) as u32).to_le_bytes());
    out.extend_from_slice(&((track.channels * stride) as u16).to_le_bytes());
    out.extend_from_slice(&format.bits().to_le_bytes());
    if extended {
        out.extend_from_slice(&22u16.to_le_bytes());
        out.extend_from_slice(&format.bits().to_le_bytes());
        out.extend_from_slice(&channel_mask(track.channels).to_le_bytes());
        let mut subformat = [0u8; 16];
        subformat[0..2].copy_from_slice(&inner_code.to_le_bytes());
        subformat[6] = 0x10;
        subformat[8] = 0x80;
        subformat[10] = 0xaa;
        subformat[12] = 0x38;
        subformat[13] = 0x9b;
        subformat[14] = 0x71;
        out.extend_from_slice(&subformat);
    } else {
        out.extend_from_slice(&0u16.to_le_bytes());
    }
    out.extend_from_slice(b"data");
    out.extend_from_slice(&(body_len as u32).to_le_bytes());
    for frame in 0..frames {
        for channel in 0..track.channels {
            let value = track.samples[frame * track.channels + channel].clamp(-1.0, 1.0);
            match format {
                WaveFormat::Pcm16 => out
                    .extend_from_slice(&((value * 32767.0).round() as i16).to_le_bytes()),
                WaveFormat::Pcm24 => {
                    let value = (value * 8388607.0).round() as i32;
                    out.push((value & 0xff) as u8);
                    out.push(((value >> 8) & 0xff) as u8);
                    out.push(((value >> 16) & 0xff) as u8);
                }
                WaveFormat::Pcm32 => out
                    .extend_from_slice(&((value * 2147483647.0).round() as i32).to_le_bytes()),
                WaveFormat::Float32 => out.extend_from_slice(&value.to_le_bytes()),
            }
        }
    }
    std::fs::write(path, out).map_err(|error| format!("{}: {error}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;
    use std::process::Command;

    const RATE: u32 = 48000;

    /// A sine of the given frequency and amplitude.
    fn tone(seconds: f64, frequency: f64, amplitude: f64) -> Vec<f32> {
        let count = (RATE as f64 * seconds).round() as usize;
        (0..count)
            .map(|i| {
                (amplitude * (TWO_PI * frequency * i as f64 / RATE as f64).sin()) as f32
            })
            .collect()
    }

    /// The same deterministic noise the measurements are pinned against.
    ///
    /// A mixing integer generator with a long period, so the fixture is the
    /// same on every machine and every run.
    fn fixture_noise(count: usize) -> Vec<f32> {
        let mut state = 0u64;
        (0..count)
            .map(|_| {
                state = state.wrapping_add(1);
                let mut z = state;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58476D1CE4E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D049BB133111EB);
                let bits = (z ^ (z >> 31)) >> 11;
                ((bits as f64 / (1u64 << 53) as f64) * 2.0 - 1.0) as f32
            })
            .collect()
    }

    /// The root mean square of one channel.
    fn rms_of(samples: &[f32]) -> f64 {
        (samples
            .iter()
            .map(|value| f64::from(*value) * f64::from(*value))
            .sum::<f64>()
            / samples.len() as f64)
            .sqrt()
    }

    /// The amplitude of one frequency component, by correlation over the
    /// second half of the samples.
    fn component(samples: &[f32], rate: u32, frequency: f64) -> f64 {
        let half = samples.len() / 2;
        let mut sine = 0.0;
        let mut cosine = 0.0;
        for (index, value) in samples[half..].iter().enumerate() {
            let angle = TWO_PI * frequency * index as f64 / rate as f64;
            sine += f64::from(*value) * angle.sin();
            cosine += f64::from(*value) * angle.cos();
        }
        2.0 * (sine * sine + cosine * cosine).sqrt() / (samples.len() - half) as f64
    }

    /// The steady-state amplitude ratio of the loudness weighting at one
    /// frequency.
    fn steady_ratio(frequency: f64) -> f64 {
        let signal = tone(4.0, frequency, 1.0);
        let mut weighting = LoudnessWeighting::new(RATE);
        let mut peak: f64 = 0.0;
        for (index, value) in signal.iter().enumerate() {
            let weighted = weighting.process(f64::from(*value));
            if index >= signal.len() / 2 {
                peak = peak.max(weighted.abs());
            }
        }
        peak
    }

    fn track(channels: Vec<Vec<f32>>) -> Soundtrack {
        Soundtrack::from_channels(RATE, channels)
    }

    #[test]
    fn an_arrangement_maps_every_channel_to_a_part() {
        let five = ChannelLayout::surround_five();
        assert_eq!(
            five.roles(),
            vec![
                ChannelRole::Left,
                ChannelRole::Right,
                ChannelRole::Center,
                ChannelRole::LowFrequency,
                ChannelRole::LeftSurround,
                ChannelRole::RightSurround,
            ]
        );
        let seven = ChannelLayout::surround_seven();
        assert_eq!(
            seven.roles(),
            vec![
                ChannelRole::Left,
                ChannelRole::Right,
                ChannelRole::Center,
                ChannelRole::LowFrequency,
                ChannelRole::LeftSurround,
                ChannelRole::RightSurround,
                ChannelRole::LeftSurroundBack,
                ChannelRole::RightSurroundBack,
            ]
        );
        // The fronts and the centre carry the same weight, a surround more,
        // and the low-frequency channel none.
        assert_eq!(five.weight(0), 1.0);
        assert_eq!(five.weight(2), 1.0);
        assert!((five.weight(4) - SURROUND_WEIGHT).abs() < 1e-12);
        assert_eq!(five.weight(3), 0.0);
        assert_eq!(ChannelLayout::from_channels(6), Some(ChannelLayout::surround_five()));
        assert_eq!(ChannelLayout::from_channels(9), None);
    }

    #[test]
    fn the_loudness_weighting_follows_the_published_response() {
        // The published response of the two pre-filters, measured as the
        // steady-state ratio of a unit sine at four frequencies.
        assert!((steady_ratio(50.0) - 0.6326).abs() < 0.01);
        assert!((steady_ratio(1000.0) - 1.0767).abs() < 0.01);
        assert!((steady_ratio(3000.0) - 1.5183).abs() < 0.02);
        assert!((steady_ratio(20000.0) - 1.5848).abs() < 0.01);
    }

    #[test]
    fn a_known_tone_measures_at_the_published_loudness() {
        let one = tone(3.0, 1000.0, 1.0);
        let mono = measure(&track(vec![one.clone()])).integrated.expect("measured");
        assert!(
            (mono - (-3.04575)).abs() < 1e-3,
            "a 0 dBFS 1 kHz tone in mono measures {mono}"
        );
        let stereo = measure(&track(vec![one.clone(), one])).integrated.expect("measured");
        assert!(
            (stereo - (-0.03545)).abs() < 1e-3,
            "the same tone in stereo measures {stereo}"
        );
        let noise = measure(&track(vec![fixture_noise(3 * RATE as usize)])).integrated;
        let noise = noise.expect("measured");
        assert!(
            (noise - (-1.65042)).abs() < 1e-3,
            "the noise fixture measures {noise}"
        );
    }

    #[test]
    fn stereo_measures_three_decibels_above_mono() {
        let one = tone(3.0, 1000.0, 1.0);
        let mono = measure(&track(vec![one.clone()])).integrated.expect("measured");
        let stereo = measure(&track(vec![one.clone(), one])).integrated.expect("measured");
        // Two identical fronts carry twice the energy, which is three
        // decibels, and the measurement says so.
        assert!((stereo - mono - 3.0103).abs() < 0.01);
    }

    #[test]
    fn the_relative_gate_leaves_a_quiet_passage_out() {
        let loud = tone(6.0, 1000.0, 0.5);
        let quiet = tone(6.0, 1000.0, 0.01);
        let mut signal = loud.clone();
        signal.extend_from_slice(&quiet);
        let report = measure(&track(vec![signal]));
        let integrated = report.integrated.expect("measured");
        assert!(
            (integrated - (-9.17624)).abs() < 1e-3,
            "the gated programme measures {integrated}"
        );
        let relative = report.relative_gate.expect("gated");
        assert!((relative - (-22.07489)).abs() < 1e-3);
        let range = report.range.expect("ranged");
        assert!((range - 33.9794).abs() < 1e-3);
        // The quiet passage alone sits far below the gate, and the loud
        // passage alone is what the gate kept.
        let quiet_alone = measure(&track(vec![quiet])).integrated.expect("measured");
        assert!((quiet_alone - (-43.04574)).abs() < 1e-3);
        assert!(quiet_alone < relative);
        let loud_alone = measure(&track(vec![loud])).integrated.expect("measured");
        assert!((loud_alone - (-9.06634)).abs() < 1e-3);
    }

    #[test]
    fn an_all_silence_soundtrack_measures_nothing() {
        let silence = track(vec![vec![0.0f32; 3 * RATE as usize]]);
        let report = measure(&silence);
        assert!(report.integrated.is_none());
        assert!(report.relative_gate.is_none());
        assert!(report.max_momentary.is_none());
        assert!(report.range.is_none());
    }

    #[test]
    fn the_true_peak_of_a_unit_sine_is_unit() {
        let report = measure(&track(vec![tone(1.0, 1000.0, 1.0)]));
        let peak = 10f64.powf(report.max_true_peak / 20.0);
        assert!(
            (peak - 1.0).abs() < 0.005,
            "a unit sine measures a true peak of {peak}"
        );
        // A fast sine, close to a quarter of the sample rate, still comes
        // back at unity within the interpolation error.
        let fast = measure(&track(vec![tone(0.025, 9600.0, 1.0)]));
        let fast_peak = 10f64.powf(fast.max_true_peak / 20.0);
        assert!((fast_peak - 0.999107).abs() < 0.005);
    }

    #[test]
    fn the_true_peak_finds_peaks_between_samples() {
        let report = measure(&track(vec![fixture_noise(3 * RATE as usize)]));
        let sample = 10f64.powf(report.sample_peak / 20.0);
        let true_peak = 10f64.powf(report.max_true_peak / 20.0);
        // The reconstruction between the samples finds peaks the samples
        // themselves hide, which is the whole point of the measurement.
        assert!(
            true_peak > sample + 0.05,
            "true peak {true_peak} against sample peak {sample}"
        );
        assert!((true_peak - 1.817192).abs() < 0.02);
    }

    #[test]
    fn every_interpolation_phase_covers_a_steady_signal() {
        let phases = interpolation_phases();
        assert_eq!(phases.len(), 4);
        assert_eq!(phases[0].len(), 2 * OVERSAMPLE_HALF + 1);
        // The centre phase adds up to one, so a steady signal comes back
        // unchanged, and the quarter phases sit close to it.
        for phase in &phases {
            let sum: f64 = phase.iter().sum();
            assert!(sum > 0.98 && sum <= 1.0 + 1e-9, "phase sum {sum}");
        }
        let centre: f64 = phases[0].iter().sum();
        assert!((centre - 1.0).abs() < 1e-8);
    }

    #[test]
    fn a_fold_leaves_the_arrangement_alone() {
        let left = tone(0.1, 1000.0, 0.5);
        let right = tone(0.1, 440.0, 0.5);
        let source = track(vec![left, right]);
        let folded = downmix(&source, DownmixTarget::Source, LowFrequencyRouting::Drop);
        assert_eq!(folded, source);
    }

    #[test]
    fn a_fold_places_the_centre_in_both_fronts() {
        let left = tone(0.1, 1000.0, 1.0);
        let centre = tone(0.1, 1000.0, 1.0);
        let zero = vec![0.0f32; left.len()];
        // 5.1: L R C LFE Ls Rs, with only the fronts and the centre active.
        let source = track(vec![left.clone(), zero.clone(), centre.clone(), zero.clone(), zero.clone(), zero]);
        let folded = downmix(&source, DownmixTarget::Stereo, LowFrequencyRouting::Drop);
        assert_eq!(folded.channels, 2);
        for frame in 0..folded.frames() {
            let expected_left = f64::from(left[frame]) + HALF_POWER * f64::from(centre[frame]);
            let expected_right = HALF_POWER * f64::from(centre[frame]);
            assert!(
                (f64::from(folded.samples[frame * 2]) - expected_left).abs() < 1e-5,
                "left front at frame {frame}"
            );
            assert!(
                (f64::from(folded.samples[frame * 2 + 1]) - expected_right).abs() < 1e-5,
                "right front at frame {frame}"
            );
        }
    }

    #[test]
    fn a_fold_folds_the_backs_into_the_sides() {
        let back = tone(0.01, 1000.0, 1.0);
        let zero = vec![0.0f32; back.len()];
        // 7.1: L R C LFE Ls Rs Lsr Rsr, with only the back left active.
        let source = track(vec![
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            back.clone(),
            zero,
        ]);
        let folded = downmix(&source, DownmixTarget::SurroundFive, LowFrequencyRouting::Drop);
        assert_eq!(folded.channels, 6);
        for frame in 0..folded.frames() {
            // The back left lands in the surround left at minus three
            // decibels, and the back right in the surround right.
            let expected = HALF_POWER * f64::from(back[frame]);
            assert!(
                (f64::from(folded.samples[frame * 6 + 4]) - expected).abs() < 1e-5,
                "surround left at frame {frame}"
            );
            assert!(folded.samples[frame * 6 + 5].abs() < 1e-6);
        }
    }

    #[test]
    fn a_fold_to_mono_keeps_a_dual_mono_soundtrack_intact() {
        let left = tone(0.1, 1000.0, 0.5);
        let source = track(vec![left.clone(), left.clone()]);
        let folded = downmix(&source, DownmixTarget::Mono, LowFrequencyRouting::Drop);
        assert_eq!(folded.channels, 1);
        for frame in 0..folded.frames() {
            assert!(
                (f64::from(folded.samples[frame]) - f64::from(left[frame])).abs() < 1e-5,
                "mono at frame {frame}"
            );
        }
        // A centre on its own comes down to minus three decibels of the
        // front weight, so it does not dominate the mono fold.
        let zero = vec![0.0f32; left.len()];
        let centred = track(vec![
            zero.clone(),
            zero.clone(),
            left.clone(),
            zero.clone(),
            zero.clone(),
            zero,
        ]);
        let mono = downmix(&centred, DownmixTarget::Mono, LowFrequencyRouting::Drop);
        for frame in 0..mono.frames() {
            let expected = 0.35355339059327373 * f64::from(left[frame]);
            assert!((f64::from(mono.samples[frame]) - expected).abs() < 1e-5);
        }
    }

    #[test]
    fn the_low_frequency_channel_leaves_a_fold_unless_routed() {
        let zero = vec![0.0f32; 480];
        let low = tone(0.01, 40.0, 1.0);
        // 5.1 with only the low-frequency channel active.
        let source = track(vec![
            zero.clone(),
            zero.clone(),
            zero.clone(),
            low.clone(),
            zero.clone(),
            zero,
        ]);
        let dropped = downmix(&source, DownmixTarget::Stereo, LowFrequencyRouting::Drop);
        assert!(dropped.samples.iter().all(|value| value.abs() < 1e-6));
        let routed = downmix(&source, DownmixTarget::Stereo, LowFrequencyRouting::ToFront);
        for frame in 0..routed.frames() {
            let expected = LOW_FREQUENCY_LEVEL * f64::from(low[frame]);
            assert!((f64::from(routed.samples[frame * 2]) - expected).abs() < 1e-5);
            assert!((f64::from(routed.samples[frame * 2 + 1]) - expected).abs() < 1e-5);
        }
        // Routed to the surrounds, and a stereo target has none, so it goes
        // nowhere rather than into the fronts.
        let nowhere = downmix(&source, DownmixTarget::Stereo, LowFrequencyRouting::ToSurround);
        assert!(nowhere.samples.iter().all(|value| value.abs() < 1e-6));
    }

    #[test]
    fn the_selection_prefers_the_language_and_the_role() {
        let silent = Soundtrack::new(RATE, 1, vec![0.0; 48]);
        let labelled = |language: &str, role: TrackRole| AudioTrack {
            language: language.into(),
            role,
            soundtrack: silent.clone(),
        };
        let tracks = vec![
            labelled("eng", TrackRole::Main),
            labelled("eng", TrackRole::Commentary),
            labelled("fra", TrackRole::Main),
        ];
        let request = TrackRequest {
            language: Some("en".into()),
            role: TrackRole::Main,
        };
        assert_eq!(select(&tracks, &request), Some(0));
        let request = TrackRequest {
            language: Some("en".into()),
            role: TrackRole::Commentary,
        };
        assert_eq!(select(&tracks, &request), Some(1));
        let request = TrackRequest {
            language: Some("fr".into()),
            role: TrackRole::Main,
        };
        assert_eq!(select(&tracks, &request), Some(2));
        // No track speaks the language, so the first track with the role
        // wins, and the order of the container breaks the tie.
        let request = TrackRequest {
            language: Some("de".into()),
            role: TrackRole::Main,
        };
        assert_eq!(select(&tracks, &request), Some(0));
        let tracks = vec![
            labelled("eng", TrackRole::Main),
            labelled("deu", TrackRole::Descriptive),
        ];
        let request = TrackRequest {
            language: Some("de".into()),
            role: TrackRole::Descriptive,
        };
        assert_eq!(select(&tracks, &request), Some(1));
        assert_eq!(select(&[], &TrackRequest::default()), None);
    }

    #[test]
    fn a_commentary_is_held_below_the_main_track() {
        let main = tone(2.0, 1000.0, 0.5);
        let commentary = tone(2.0, 1000.0, 0.5);
        let tracks = vec![
            AudioTrack {
                language: "eng".into(),
                role: TrackRole::Main,
                soundtrack: track(vec![main.clone()]),
            },
            AudioTrack {
                language: "eng".into(),
                role: TrackRole::Commentary,
                soundtrack: track(vec![commentary]),
            },
        ];
        let ducked = mix(&tracks, &[0, 1], &MixRequest::default()).expect("mixed");
        let unducked = mix(
            &tracks,
            &[0, 1],
            &MixRequest {
                duck_threshold: 10.0,
                ..Default::default()
            },
        )
        .expect("mixed");
        // Past the attack, the ducked mix holds the commentary down while
        // the main track is active, so it stays quieter than the same mix
        // with the ducking switched off.
        let tail_peak = |sound: &Soundtrack| {
            sound.samples[sound.frames() / 2..]
                .iter()
                .fold(0.0f32, |peak, value| peak.max(value.abs()))
        };
        assert!(
            tail_peak(&ducked) < tail_peak(&unducked) - 0.1,
            "ducked {} against unducked {}",
            tail_peak(&ducked),
            tail_peak(&unducked)
        );
    }

    #[test]
    fn the_hum_filter_removes_mains_hum() {
        let speech = tone(4.0, 1000.0, 0.5);
        let hum = tone(4.0, 50.0, 0.5);
        let mixed: Vec<f32> = speech.iter().zip(&hum).map(|(a, b)| a + b).collect();
        let before = component(&mixed, RATE, 50.0);
        assert!((before - 0.5).abs() < 0.02);
        let settings = SpeechCleanup {
            hum_frequency: 50.0,
            ..Default::default()
        };
        let cleaned = clean_channel(&mixed, RATE, &settings);
        let after = component(&cleaned, RATE, 50.0);
        let speech_after = component(&cleaned, RATE, 1000.0);
        assert!(after < 0.02, "the hum measures {after} after the cut");
        assert!((speech_after - 0.5).abs() < 0.02);
    }

    #[test]
    fn the_rumble_filter_removes_subsonic_content() {
        let low = tone(4.0, 25.0, 0.5);
        let speech = tone(4.0, 1000.0, 0.5);
        let mixed: Vec<f32> = low.iter().zip(&speech).map(|(a, b)| a + b).collect();
        let settings = SpeechCleanup {
            rumble_cutoff: 80.0,
            ..Default::default()
        };
        let cleaned = clean_channel(&mixed, RATE, &settings);
        let after = component(&cleaned, RATE, 25.0);
        let speech_after = component(&cleaned, RATE, 1000.0);
        // A two-pole high-pass at 80 Hz takes 25 Hz down by about twenty
        // decibels and leaves the speech band alone.
        assert!(after < 0.08, "the rumble measures {after} after the cut");
        assert!((speech_after - 0.5).abs() < 0.02);
    }

    #[test]
    fn the_presence_filter_lifts_speech() {
        let low = tone(4.0, 1000.0, 0.5);
        let presence = tone(4.0, 3000.0, 0.5);
        let mixed: Vec<f32> = low.iter().zip(&presence).map(|(a, b)| a + b).collect();
        let settings = SpeechCleanup {
            presence_frequency: 3000.0,
            presence_gain: 3.0,
            ..Default::default()
        };
        let cleaned = clean_channel(&mixed, RATE, &settings);
        let band = component(&cleaned, RATE, 3000.0) / component(&mixed, RATE, 3000.0);
        let speech = component(&cleaned, RATE, 1000.0);
        // The speech band comes up by about three decibels and the rest of
        // the programme barely moves.
        assert!(band > 1.25 && band < 1.6, "the band measures {band}");
        assert!((speech - 0.5).abs() < 0.05);
    }

    #[test]
    fn the_noise_gate_holds_a_quiet_passage_down() {
        let loud = tone(3.0, 1000.0, 0.5);
        let quiet = tone(3.0, 1000.0, 0.02);
        let mut signal = loud.clone();
        signal.extend_from_slice(&quiet);
        let settings = SpeechCleanup {
            gate_threshold: 0.05,
            gate_ratio: 4.0,
            ..Default::default()
        };
        let cleaned = clean_channel(&signal, RATE, &settings);
        // The loud passage comes through untouched and the quiet passage is
        // pushed well below where it arrived. The quiet window is the last
        // second, past the time the gate needs to close on the passage.
        let loud_after = rms_of(&cleaned[RATE as usize..2 * RATE as usize]);
        let quiet_before = rms_of(&signal[3 * RATE as usize..]);
        let quiet_after = rms_of(&cleaned[5 * RATE as usize..]);
        assert!((loud_after - 0.3536).abs() < 0.02, "loud measures {loud_after}");
        assert!(
            quiet_after < quiet_before * 0.1,
            "quiet measures {quiet_after} against {quiet_before}"
        );
    }

    #[test]
    fn the_click_replacement_smooths_an_impulse() {
        let mut signal = vec![0.0f32; 1000];
        signal[500] = 0.9;
        de_click(&mut signal, 0.3);
        // The impulse is gone and the waveform around it is untouched.
        assert!(signal[500].abs() < 0.05);
        assert!(signal[499].abs() < 1e-6);
        assert!(signal[501].abs() < 1e-6);
        // A genuine waveform, where every step is small, is left alone.
        let music = tone(1.0, 1000.0, 0.5);
        let mut copy = music.clone();
        de_click(&mut copy, 0.9);
        for (before, after) in music.iter().zip(&copy) {
            assert!((f64::from(*before) - f64::from(*after)).abs() < 1e-6);
        }
    }

    #[test]
    fn mastering_brings_a_soundtrack_to_its_target() {
        let noise = fixture_noise(3 * RATE as usize);
        let source = track(vec![noise]);
        let request = MasteringRequest {
            target_loudness: -23.0,
            ..Default::default()
        };
        let (finished, report) = master(&source, &request).expect("mastered");
        assert_eq!(finished.frames(), source.frames());
        let after = report.after.integrated.expect("measured after");
        assert!(
            (after - (-23.0)).abs() < 0.1,
            "the finished soundtrack measures {after}"
        );
        // The peaks stay under the ceiling and the limiter never had to act.
        assert!(!report.limited);
        assert!(report.after.max_true_peak < -1.0);
        assert!(
            finished
                .samples
                .iter()
                .all(|value| value.abs() <= 1.0)
        );
    }

    #[test]
    fn mastering_holds_the_peak_ceiling() {
        let noise = fixture_noise(2 * RATE as usize);
        let source = track(vec![noise]);
        let request = MasteringRequest {
            target_loudness: -1.0,
            peak_ceiling: -3.0,
            ..Default::default()
        };
        let (finished, report) = master(&source, &request).expect("mastered");
        assert!(report.limited, "the limiter should have engaged");
        // The limiter holds the sample peaks at the ceiling, the clamp keeps
        // every sample inside full scale, and the reconstruction overshoot
        // of noise stays within a few decibels of full scale.
        assert!(report.after.sample_peak <= 0.0);
        assert!(report.after.max_true_peak < 5.5);
        assert!(report.after.max_true_peak > -12.0);
        assert!(
            finished
                .samples
                .iter()
                .all(|value| value.abs() <= 1.0)
        );
    }

    #[test]
    fn mastering_reports_what_it_delivered() {
        let noise = fixture_noise(2 * RATE as usize);
        let source = track(vec![noise]);
        let request = MasteringRequest {
            target_loudness: -23.0,
            ..Default::default()
        };
        let (_, report) = master(&source, &request).expect("mastered");
        let before = report.before.integrated.expect("measured before");
        let after = report.after.integrated.expect("measured after");
        // The gain is the distance between the target and what arrived, and
        // the report describes the finished soundtrack, not the request.
        assert!((report.gain - (-23.0 - before)).abs() < 1e-9);
        assert!((after - (before + report.gain)).abs() < 0.1);
        assert!((report.before.seconds - 2.0).abs() < 1e-9);
    }

    #[test]
    fn mastering_folds_and_cleans_in_one_pass() {
        let noise = fixture_noise(2 * RATE as usize);
        let zero = vec![0.0f32; noise.len()];
        let low = tone(2.0, 40.0, 0.8);
        let source = track(vec![
            noise.clone(),
            zero.clone(),
            zero.clone(),
            low,
            zero.clone(),
            zero,
        ]);
        let request = MasteringRequest {
            target_loudness: -23.0,
            target: DownmixTarget::Stereo,
            low_frequency: LowFrequencyRouting::ToFront,
            cleanup: SpeechCleanup {
                rumble_cutoff: 60.0,
                hum_frequency: 50.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (finished, report) = master(&source, &request).expect("mastered");
        assert_eq!(finished.channels, 2);
        assert_eq!(finished.frames(), source.frames());
        let after = report.after.integrated.expect("measured after");
        assert!((after - (-23.0)).abs() < 0.5, "the finished pass measures {after}");
    }

    #[test]
    fn an_empty_soundtrack_is_refused() {
        let empty = Soundtrack::new(RATE, 1, vec![]);
        assert!(master(&empty, &MasteringRequest::default()).is_err());
        let tracks = vec![AudioTrack {
            language: "eng".into(),
            role: TrackRole::Main,
            soundtrack: Soundtrack::new(RATE, 1, vec![0.0; 48]),
        }];
        assert!(mix(&tracks, &[], &MixRequest::default()).is_err());
    }

    #[test]
    fn a_wave_file_round_trips() {
        let dir = std::env::temp_dir().join("audio-mastering-wave-test");
        let _ = std::fs::create_dir_all(&dir);
        let left = tone(0.05, 1000.0, 0.5);
        let right = tone(0.05, 440.0, 0.25);
        let source = track(vec![left, right]);
        let rejected = dir.join("sound.mkv");
        assert!(write_wave(&rejected, &source, WaveFormat::Float32).is_err());
        assert!(!rejected.exists());

        let path = dir.join("stereo.wav");
        write_wave(&path, &source, WaveFormat::Float32).expect("write");
        let read = read_wave(&path).expect("read");
        assert_eq!(read.sample_rate, RATE);
        assert_eq!(read.channels, 2);
        assert_eq!(read.frames(), source.frames());
        for (a, b) in read.samples.iter().zip(&source.samples) {
            assert!((f64::from(*a) - f64::from(*b)).abs() < 1e-6);
        }

        // Twenty-four bits carry the sign, so a negative sample comes back
        // as the sample that went in.
        let path = dir.join("pcm24.wav");
        write_wave(&path, &source, WaveFormat::Pcm24).expect("write");
        let read = read_wave(&path).expect("read");
        for (a, b) in read.samples.iter().zip(&source.samples) {
            assert!((f64::from(*a) - f64::from(*b)).abs() < 1e-4);
        }

        // A surround arrangement takes the extended header path.
        let zero = vec![0.0f32; source.frames()];
        let surround = track(vec![
            source.channel(0),
            source.channel(1),
            zero.clone(),
            zero.clone(),
            zero.clone(),
            zero,
        ]);
        let path = dir.join("surround.wav");
        write_wave(&path, &surround, WaveFormat::Pcm16).expect("write");
        let read = read_wave(&path).expect("read");
        assert_eq!(read.channels, 6);
        assert_eq!(read.frames(), surround.frames());
        for (a, b) in read.samples.iter().zip(&surround.samples) {
            assert!((f64::from(*a) - f64::from(*b)).abs() < 1e-3);
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn the_module_holds_no_way_to_start_a_program() {
        // The product part of this file is read at compile time, so this
        // check cannot be fooled by a program added later.
        let source = include_str!("audio_mastering.rs");
        let product = source.split("#[cfg(test)]").next().unwrap_or(source);
        for needle in ["Command", "std::process", "process::Command", "CommandExt"] {
            assert!(
                !product.contains(needle),
                "the product can start a program: {needle}"
            );
        }
    }

    /// Write a program that leaves a mark when it starts.
    ///
    /// The mark is what proves the chain never reached for an outside
    /// program: the decoy stands in for every external media tool at once.
    fn write_decoy(path: &std::path::Path, mark: &std::path::Path) {
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let script = format!(
                "#!/bin/sh\nprintf started > '{}'\nexit 1\n",
                mark.display()
            );
            std::fs::write(path, script).expect("decoy");
            let mut permissions = std::fs::metadata(path).expect("metadata").permissions();
            permissions.set_mode(0o755);
            std::fs::set_permissions(path, permissions).expect("permissions");
        }
        #[cfg(windows)]
        {
            let script =
                format!("@echo off\r\necho started > \"{}\"\r\nexit /b 1\r\n", mark.display());
            std::fs::write(path.with_extension("bat"), script).expect("decoy");
        }
        #[cfg(not(any(unix, windows)))]
        {
            let _ = (path, mark);
        }
    }

    /// Master inside this process, with a decoy program in front of it.
    #[test]
    #[ignore]
    fn the_mastering_runs_inside_the_process() {
        let mark = std::env::var_os("AUDIO_MASTERING_MARK")
            .map(PathBuf::from)
            .unwrap_or_else(|| std::env::temp_dir().join("audio-mastering-mark"));
        let source = track(vec![fixture_noise(RATE as usize)]);
        let request = MasteringRequest {
            target_loudness: -23.0,
            cleanup: SpeechCleanup {
                rumble_cutoff: 60.0,
                hum_frequency: 50.0,
                ..Default::default()
            },
            ..Default::default()
        };
        let (finished, report) = master(&source, &request).expect("mastered");
        assert!(report.after.integrated.is_some());
        assert!(finished.frames() > 0);
        assert!(!mark.exists(), "an external program was started");
    }

    #[test]
    fn the_mastering_never_starts_an_external_program() {
        let dir = std::env::temp_dir().join("audio-mastering-no-spawn");
        let _ = std::fs::create_dir_all(&dir);
        let mark = dir.join("started");
        for name in ["ffmpeg", "ffprobe", "sox", "r128gain"] {
            write_decoy(&dir.join(name), &mark);
        }

        // The work runs in a child process, so the decoy is only ever on
        // the path of that child.
        let exe = std::env::current_exe().expect("test binary");
        let path = std::env::var("PATH").unwrap_or_default();
        let status = Command::new(exe)
            .args([
                "--exact",
                "audio_mastering::tests::the_mastering_runs_inside_the_process",
                "--ignored",
                "--nocapture",
            ])
            .env("AUDIO_MASTERING_MARK", &mark)
            .env(
                "PATH",
                format!("{}{}{}", dir.display(), std::path::MAIN_SEPARATOR, path),
            )
            .status()
            .expect("child");
        assert!(status.success(), "the mastering did not finish");
        assert!(
            !mark.exists(),
            "the mastering started an external program"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }
}
