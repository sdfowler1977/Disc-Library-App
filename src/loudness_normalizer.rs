//! Broadcast loudness and true-peak normalization in two passes.
//!
//! Everything here is plain safe Rust over the soundtrack types the product
//! already carries: there is no external program, no unsafe code, and the same
//! programme always produces the same output on every core count.
//!
//! The module holds four things.
//!
//! - the ITU-R BS.1770-4 K-weighting filter, a high shelf followed by a
//!   high-pass removal, held at the published coefficients for forty-eight
//!   kilohertz and derived from the published analog constants at every other
//!   rate;
//! - the measurement: momentary, short-term and integrated loudness under the
//!   two-stage absolute and relative gate, the loudness range of EBU Tech
//!   3342, and an oversampled true-peak reading whose oversampling factor,
//!   kernel length and window are all request fields;
//! - the look-ahead brickwall true-peak limiter and the downward dynamics
//!   stage that narrows a loudness range toward a requested range;
//! - the two-pass normalizer that measures, applies gain, limits, measures
//!   again and corrects until the programme sits inside the requested
//!   tolerance, plus the batch driver and the audit report it writes.
//!
//! The operation at the foot of the module carries its requests and its
//! reports as JSON, so the command line, the RPC surface and the settings
//! panel all speak the same document.

use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

// ---------------------------------------------------------------------------
// The published constants of the measurements
// ---------------------------------------------------------------------------

/// The high shelf of the weighting: the published corner, resonance and gain.
const SHELF_CUTOFF: f64 = 1681.9744509555319;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The high-pass removal of the weighting: the published corner and resonance.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The offset every loudness reading carries, in loudness units.
const LOUDNESS_OFFSET: f64 = -0.691;

/// The weight a surround channel carries in a measurement.
const SURROUND_WEIGHT: f64 = 1.41;

/// The published coefficients of the shelf at forty-eight kilohertz.
const PUBLISHED_SHELF: [f64; 5] = [
    1.53512485958697,
    -2.69169618940638,
    1.19839281085285,
    -1.69065929318241,
    0.73248077421585,
];

/// The published coefficients of the high-pass removal at forty-eight kilohertz.
const PUBLISHED_RUMBLE: [f64; 5] = [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621];

/// The sample rate at which the published coefficient pair is exact.
const PUBLISHED_RATE: u32 = 48000;

// ---------------------------------------------------------------------------
// The delivery profiles
// ---------------------------------------------------------------------------

/// The EBU R128 delivery profile: twenty-three loudness units, one decibel
/// below full scale on the true-peak scale.
pub const PROFILE_EBU_R128: &str = "ebu_r128";

/// The ATSC A/85 delivery profile: twenty-four loudness units referenced to
/// absolute zero, two decibels below full scale on the true-peak scale.
pub const PROFILE_ATSC_A85: &str = "atsc_a85";

/// A request that names its own targets instead of taking them from a profile.
pub const PROFILE_CUSTOM: &str = "custom";

/// Every profile the operation accepts, in the order the panel lists them.
pub const PROFILES: &[&str] = &[PROFILE_EBU_R128, PROFILE_ATSC_A85, PROFILE_CUSTOM];

/// The target loudness of a profile, in loudness units.
fn profile_loudness(profile: &str) -> Option<f64> {
    match profile {
        PROFILE_EBU_R128 => Some(-23.0),
        PROFILE_ATSC_A85 => Some(-24.0),
        _ => None,
    }
}

/// The true-peak ceiling of a profile, in decibels relative to true peak.
fn profile_ceiling(profile: &str) -> Option<f64> {
    match profile {
        PROFILE_EBU_R128 => Some(-1.0),
        PROFILE_ATSC_A85 => Some(-2.0),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// The published bounds a request may not cross
// ---------------------------------------------------------------------------

/// The greatest oversampling factor the true-peak reader accepts.
pub const MAX_OVERSAMPLE: usize = 32;

/// The greatest true-peak kernel half length, in taps per side.
pub const MAX_PEAK_KERNEL_HALF: usize = 64;

/// The greatest momentary window, in milliseconds.
pub const MAX_MOMENTARY_MS: u64 = 3000;

/// The greatest short-term window, in milliseconds.
pub const MAX_SHORT_TERM_MS: u64 = 30000;

/// The greatest analysis stride, in milliseconds.
pub const MAX_ANALYSIS_HOP_MS: u64 = 3000;

/// The greatest number of normalizing passes one file takes.
pub const MAX_PASSES: u64 = 64;

/// The greatest worker count the operation starts.
pub const MAX_WORKERS: usize = 1024;

/// The greatest number of sources one batch carries.
pub const MAX_SOURCES: usize = 65536;

/// The greatest true-peak kernel window, the Kaiser beta of the interpolation.
pub const MAX_PEAK_KERNEL_WINDOW: f64 = 20.0;

/// The greatest limiter timing, in milliseconds.
pub const MAX_LIMITER_MS: f64 = 2000.0;

/// The greatest absolute gate, in loudness units, measured from silence.
pub const MAX_ABSOLUTE_GATE: f64 = 0.0;

/// The greatest relative gate step, in loudness units.
pub const MAX_RELATIVE_GATE: f64 = 60.0;

/// The greatest target loudness magnitude, in loudness units.
pub const MAX_TARGET_LOUDNESS: f64 = 200.0;

/// The greatest true-peak ceiling magnitude, in decibels.
pub const MAX_CEILING: f64 = 60.0;

/// The greatest loudness-range target, in loudness units.
pub const MAX_TARGET_RANGE: f64 = 200.0;

/// The greatest convergence tolerance, in loudness units.
pub const MAX_TOLERANCE: f64 = 60.0;

/// The greatest dynamics ratio the range shaping accepts.
pub const MAX_DYNAMICS_RATIO: f64 = 100.0;

// ---------------------------------------------------------------------------
// One two-pole section
// ---------------------------------------------------------------------------

/// One two-pole section of a biquad, in direct form one.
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
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1
            - self.a2 * self.y2;
        self.x2 = self.x1;
        self.x1 = x;
        self.y2 = self.y1;
        self.y1 = y;
        y
    }
}

/// The K-weighting filter: the high shelf followed by the high-pass removal.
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

/// The coefficients of the high shelf at one rate: the published analog shelf,
/// bilinear transformed with the corner prewarped onto the digital frequency.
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

/// The coefficients of the high-pass removal at one rate. The published filter
/// holds a double zero at zero frequency, so the numerator is held and only the
/// poles come from the bilinear transform.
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

/// The weighting coefficients at one rate. The published pair is held at
/// forty-eight kilohertz; every other rate is derived from the published
/// constants.
fn k_weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    if sample_rate == PUBLISHED_RATE {
        (PUBLISHED_SHELF, PUBLISHED_RUMBLE)
    } else {
        let rate = f64::from(sample_rate);
        (shelf_coefficients(rate), rumble_coefficients(rate))
    }
}

/// The part one channel plays in a measurement, by the channel count, in the
/// order the recommendation and the wave format extension both use: fronts and
/// centre carry one, surrounds carry the surround weight, and the low frequency
/// effects channel carries nothing.
fn measurement_weights(channels: usize) -> Vec<f64> {
    match channels {
        1 => vec![1.0],
        2 => vec![1.0, 1.0],
        3 => vec![1.0, 1.0, 1.0],
        4 => vec![1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        5 => vec![1.0, 1.0, 1.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        6 => vec![1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT],
        7 => vec![
            1.0, 1.0, 1.0, 0.0, SURROUND_WEIGHT, SURROUND_WEIGHT, SURROUND_WEIGHT,
        ],
        8 => vec![
            1.0,
            1.0,
            1.0,
            0.0,
            SURROUND_WEIGHT,
            SURROUND_WEIGHT,
            SURROUND_WEIGHT,
            SURROUND_WEIGHT,
        ],
        other => vec![1.0; other],
    }
}

/// The loudness a mean square reads, in loudness units.
fn loudness_of(mean_square: f64) -> Option<f64> {
    if mean_square <= 0.0 || !mean_square.is_finite() {
        None
    } else {
        Some(LOUDNESS_OFFSET + 10.0 * mean_square.log10())
    }
}

/// The amplitude one decibel reading on the peak scale represents.
fn amplitude_of(db: f64) -> f64 {
    10f64.powf(db / 20.0)
}

/// The decibel reading one amplitude represents on the peak scale.
fn decibels_of(amplitude: f64) -> f64 {
    if amplitude <= 0.0 {
        f64::NEG_INFINITY
    } else {
        20.0 * amplitude.log10()
    }
}

// ---------------------------------------------------------------------------
// The true-peak interpolation kernel
// ---------------------------------------------------------------------------

/// The modified Bessel function of the first kind at zero order, by its
/// series. It shapes the interpolation window.
fn bessel_zero(x: f64) -> f64 {
    let mut sum = 1.0;
    let mut term = 1.0;
    for step in 1..80 {
        term *= x * x / (4.0 * (step * step) as f64);
        sum += term;
    }
    sum
}

/// The polyphase interpolation kernel of the true-peak reader.
///
/// Each row holds one fractional position between two samples, so the rows
/// together evaluate the continuous signal between the samples the file
/// carries. The kernel is a Kaiser-windowed sinc, and each row is renormalised
/// to sum to one so an exact direct current reconstructs exactly.
fn interpolation_kernel(phases: usize, half: usize, window: f64) -> Vec<Vec<f64>> {
    let scale = bessel_zero(window);
    let radius = (half + 1) as f64;
    let taps = 2 * half + 1;
    let mut rows = Vec::with_capacity(phases);
    for phase in 0..phases {
        let offset = phase as f64 / phases as f64;
        let mut row = vec![0.0f64; taps];
        let mut sum = 0.0;
        for (index, tap) in row.iter_mut().enumerate() {
            let distance = index as f64 - half as f64;
            let argument = offset - distance;
            let sinc = if argument == 0.0 {
                1.0
            } else {
                (PI * argument).sin() / (PI * argument)
            };
            let edge = (distance / radius).abs().min(1.0);
            let shaped = bessel_zero(window * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
            *tap = sinc * shaped;
            sum += *tap;
        }
        if sum != 0.0 {
            for tap in row.iter_mut() {
                *tap /= sum;
            }
        }
        rows.push(row);
    }
    rows
}

/// The greatest amplitude the continuous signal reaches at each frame, read
/// through the oversampling kernel. The reading is the greatest amplitude any
/// one channel reaches at that frame, which is how a delivery true-peak ceiling
/// is stated; the measurement takes the greatest entry over the whole file and
/// the limiter reads the whole envelope so it can attenuate before a peak
/// arrives rather than after it.
fn true_peak_envelope(planes: &[Vec<f64>], channels: usize, kernel: &[Vec<f64>]) -> Vec<f64> {
    if planes.is_empty() || channels == 0 {
        return Vec::new();
    }
    let half = kernel[0].len() / 2;
    let length = planes[0].len();
    let mut envelope = vec![0.0f64; length];
    for (frame, slot) in envelope.iter_mut().enumerate() {
        let mut peak = 0.0f64;
        for plane in planes.iter().take(channels) {
            for row in kernel {
                let mut contribution = 0.0;
                for (tap, offset) in row.iter().enumerate() {
                    let source = frame as isize + tap as isize - half as isize;
                    if source < 0 || source as usize >= plane.len() {
                        continue;
                    }
                    contribution += plane[source as usize] * *offset;
                }
                peak = peak.max(contribution.abs());
            }
        }
        *slot = peak;
    }
    envelope
}

/// The greatest amplitude the continuous signal reaches over one programme.
fn true_peak_amplitude(planes: &[Vec<f64>], channels: usize, kernel: &[Vec<f64>]) -> f64 {
    true_peak_envelope(planes, channels, kernel)
        .into_iter()
        .fold(0.0f64, f64::max)
}

// ---------------------------------------------------------------------------
// The measurement
// ---------------------------------------------------------------------------

/// What one programme measures to, before anything is applied to it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Measurement {
    /// The gated average loudness over the whole programme.
    pub integrated_lufs: Option<f64>,
    /// The loudness range of the short-term distribution.
    pub range_lu: Option<f64>,
    /// The greatest momentary loudness.
    pub max_momentary_lufs: Option<f64>,
    /// The greatest short-term loudness.
    pub max_short_term_lufs: Option<f64>,
    /// The greatest oversampled peak, on the true-peak scale.
    pub true_peak_dbtp: f64,
    /// The greatest sample peak, on the decibel full-scale scale.
    pub sample_peak_dbfs: f64,
    /// The length of the programme, in seconds.
    pub seconds: f64,
    /// The number of gating blocks the programme carries.
    pub blocks: usize,
    /// The number of gating blocks the gate kept.
    pub gated_blocks: usize,
}

/// How one measurement is taken. Every field is a request field.
#[derive(Debug, Clone)]
pub struct MeasureSettings {
    pub momentary_ms: u64,
    pub short_term_ms: u64,
    pub hop_ms: u64,
    pub absolute_gate_lu: f64,
    pub relative_gate_lu: f64,
    pub range_low_percentile: f64,
    pub range_high_percentile: f64,
    pub oversample: usize,
    pub peak_kernel_half: usize,
    pub peak_kernel_window: f64,
}

impl Default for MeasureSettings {
    fn default() -> Self {
        Self {
            momentary_ms: 400,
            short_term_ms: 3000,
            hop_ms: 100,
            absolute_gate_lu: -70.0,
            relative_gate_lu: 10.0,
            range_low_percentile: 10.0,
            range_high_percentile: 95.0,
            oversample: 4,
            peak_kernel_half: 8,
            peak_kernel_window: 8.5,
        }
    }
}

/// The computation topology one measurement spreads its channels across. A
/// request that names a worker count narrows the topology; a request that names
/// none leaves the discovery in place.
fn measurement_topology(workers: usize) -> crate::media_pipeline::compute::ComputeTopology {
    let mut topology = crate::media_pipeline::active_topology(false);
    if workers > 0 {
        topology.default_workers = workers.min(MAX_WORKERS).max(1);
    }
    topology
}

/// Split an interleaved soundtrack into one weighted plane per channel.
fn weighted_planes(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    workers: usize,
) -> R<Vec<Vec<f64>>> {
    if channels == 0 {
        return Err("the soundtrack carries no channels".to_string());
    }
    if samples.is_empty() {
        return Err("the soundtrack carries no samples".to_string());
    }
    if samples.len() % channels != 0 {
        return Err(format!(
            "{} samples do not form whole frames of {channels} channels",
            samples.len()
        ));
    }
    if sample_rate == 0 {
        return Err("the soundtrack carries no sample rate".to_string());
    }
    let frames = samples.len() / channels;
    let indices: Vec<usize> = (0..channels).collect();
    let topology = measurement_topology(workers);
    let planes = crate::media_pipeline::compute::parallel_map(
        &topology,
        "loudness-normalizer-weight",
        &indices,
        |&index| {
            let mut filter = KWeighting::new(sample_rate);
            let mut plane = Vec::with_capacity(frames);
            for frame in 0..frames {
                plane.push(filter.process(f64::from(samples[frame * channels + index])));
            }
            plane
        },
    )
    .0;
    Ok(planes)
}

/// The weighted power of each frame: the sum over channels of the channel
/// weight times the square of the weighted sample.
fn frame_power(planes: &[Vec<f64>], weights: &[f64]) -> Vec<f64> {
    let length = planes.iter().map(|plane| plane.len()).min().unwrap_or(0);
    let mut power = vec![0.0f64; length];
    for (channel, plane) in planes.iter().enumerate() {
        let weight = weights.get(channel).copied().unwrap_or(1.0);
        if weight == 0.0 {
            continue;
        }
        for (frame, slot) in power.iter_mut().enumerate().take(length) {
            *slot += weight * plane[frame] * plane[frame];
        }
    }
    power
}

/// The greatest mean power over any window of `window` frames, strided by
/// `hop` frames. The running sum is carried across the whole file so the scan
/// stays linear, and it is re-summed from the window itself every so often so
/// the carried total cannot drift.
fn window_greatest(power: &[f64], window: usize, hop: usize) -> Option<f64> {
    if window == 0 || power.len() < window {
        return None;
    }
    let hop = hop.max(1);
    let mut best = f64::NEG_INFINITY;
    let mut sum: f64 = power[..window].iter().sum();
    let mut start = 0usize;
    let mut since_reset = 0usize;
    loop {
        let mean = sum / window as f64;
        if mean > best {
            best = mean;
        }
        start += hop;
        if start + window > power.len() {
            break;
        }
        sum -= power[start - hop..start].iter().sum::<f64>();
        sum += power[start..start + hop].iter().sum::<f64>();
        since_reset += 1;
        if since_reset >= 4096 {
            sum = power[start..start + window].iter().sum();
            since_reset = 0;
        }
    }
    Some(best)
}

/// The mean power of every non-overlapping block of `window` frames.
fn block_power(power: &[f64], window: usize) -> Vec<f64> {
    let mut blocks = Vec::new();
    let mut start = 0usize;
    while start + window <= power.len() {
        blocks.push(power[start..start + window].iter().sum::<f64>() / window as f64);
        start += window;
    }
    blocks
}

/// The percentile of a sorted slice, by linear interpolation between the two
/// neighbouring order statistics.
fn percentile(sorted: &[f64], fraction: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let position = (fraction.clamp(0.0, 100.0) / 100.0) * (sorted.len() - 1) as f64;
    let low = position.floor() as usize;
    let high = position.ceil() as usize;
    if low == high {
        return sorted.get(low).copied();
    }
    let share = position - low as f64;
    Some(sorted[low] + (sorted[high] - sorted[low]) * share)
}

/// The two-stage gate over the block loudness series. The first stage drops
/// every block at or below the absolute gate; the second drops every block more
/// than the relative step below the average of what the first stage kept, and
/// repeats until the surviving set stops changing.
fn gate_blocks(block_loudness: &mut Vec<f64>, settings: &MeasureSettings) -> Vec<f64> {
    block_loudness.retain(|value| *value > settings.absolute_gate_lu);
    if block_loudness.is_empty() {
        return Vec::new();
    }
    let mut kept = block_loudness.clone();
    for _ in 0..32 {
        let mean: f64 = kept.iter().sum::<f64>() / kept.len() as f64;
        let threshold = mean - settings.relative_gate_lu;
        let next: Vec<f64> = kept.iter().copied().filter(|v| *v > threshold).collect();
        if next.is_empty() {
            break;
        }
        if next.len() == kept.len() {
            kept = next;
            break;
        }
        kept = next;
    }
    kept
}

/// The loudness of every short-term window of a weighted power series, gated at
/// the absolute gate and sorted. The loudness range reads this distribution.
fn short_term_distribution(power: &[f64], settings: &MeasureSettings, sample_rate: u32) -> Vec<f64> {
    let short_term = ((sample_rate as u64 * settings.short_term_ms) / 1000).max(1) as usize;
    let hop = ((sample_rate as u64 * settings.hop_ms) / 1000).max(1) as usize;
    let mut distribution = Vec::new();
    let mut start = 0usize;
    while start + short_term <= power.len() {
        let sum: f64 = power[start..start + short_term].iter().sum();
        if let Some(lufs) = loudness_of(sum / short_term as f64) {
            if lufs > settings.absolute_gate_lu {
                distribution.push(lufs);
            }
        }
        start += hop;
    }
    distribution.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
    distribution
}

/// The two peak readings a delivery carries: the oversampled true peak on the
/// true-peak scale and the greatest sample peak on the decibel full-scale
/// scale. Both are read on the programme as it stands, before the weighting,
/// because a delivery ceiling is stated against the signal the listener hears
/// and not against the filter that measures its loudness.
#[derive(Debug, Clone, Copy)]
struct Peaks {
    true_peak_dbtp: f64,
    sample_peak_dbfs: f64,
}

/// Read both peak readings of one interleaved programme.
fn peaks_of(samples: &[f32], channels: usize, settings: &MeasureSettings) -> Peaks {
    let planes = split_planes(samples, channels);
    let kernel = interpolation_kernel(
        settings.oversample,
        settings.peak_kernel_half,
        settings.peak_kernel_window,
    );
    let true_peak = true_peak_amplitude(&planes, channels, &kernel);
    let sample_peak = planes
        .iter()
        .flat_map(|plane| plane.iter())
        .fold(0.0f64, |best, value| best.max(value.abs()));
    Peaks {
        true_peak_dbtp: decibels_of(true_peak),
        sample_peak_dbfs: decibels_of(sample_peak),
    }
}

/// Measure a programme whose channels are already weighted. The peak readings
/// are read separately, on the programme as it stands.
fn measure_planes(
    planes: &[Vec<f64>],
    channels: usize,
    sample_rate: u32,
    settings: &MeasureSettings,
    peaks: Peaks,
) -> R<Measurement> {
    let weights = measurement_weights(channels);
    let power = frame_power(planes, &weights);
    let frames = power.len();
    let momentary = ((sample_rate as u64 * settings.momentary_ms) / 1000).max(1) as usize;
    let short_term = ((sample_rate as u64 * settings.short_term_ms) / 1000).max(1) as usize;
    let hop = ((sample_rate as u64 * settings.hop_ms) / 1000).max(1) as usize;

    let blocks = block_power(&power, momentary);
    let mut block_loudness: Vec<f64> = blocks.iter().filter_map(|v| loudness_of(*v)).collect();
    let gated = gate_blocks(&mut block_loudness, settings);

    let max_momentary = window_greatest(&power, momentary, hop).and_then(|mean| loudness_of(mean));
    let max_short_term =
        window_greatest(&power, short_term, hop).and_then(|mean| loudness_of(mean));

    let distribution = short_term_distribution(&power, settings, sample_rate);
    let range = match (
        percentile(&distribution, settings.range_low_percentile),
        percentile(&distribution, settings.range_high_percentile),
    ) {
        (Some(low), Some(high)) if high > low => Some(high - low),
        _ => None,
    };

    Ok(Measurement {
        integrated_lufs: if gated.is_empty() {
            None
        } else {
            let mean_power: f64 = 10f64.powf(gated.iter().sum::<f64>() / gated.len() as f64 / 10.0);
            loudness_of(mean_power.max(f64::MIN_POSITIVE))
        },
        range_lu: range,
        max_momentary_lufs: max_momentary,
        max_short_term_lufs: max_short_term,
        true_peak_dbtp: peaks.true_peak_dbtp,
        sample_peak_dbfs: peaks.sample_peak_dbfs,
        seconds: frames as f64 / sample_rate as f64,
        blocks: blocks.len(),
        gated_blocks: gated.len(),
    })
}

/// Check the measurement settings a request carries against the published
/// bounds, before any programme is read.
pub fn check_measure_settings(settings: &MeasureSettings) -> R<()> {
    if settings.momentary_ms == 0 || settings.momentary_ms > MAX_MOMENTARY_MS {
        return Err(format!(
            "the momentary window must be between 1 and {MAX_MOMENTARY_MS} milliseconds"
        ));
    }
    if settings.short_term_ms == 0 || settings.short_term_ms > MAX_SHORT_TERM_MS {
        return Err(format!(
            "the short-term window must be between 1 and {MAX_SHORT_TERM_MS} milliseconds"
        ));
    }
    if settings.hop_ms == 0 || settings.hop_ms > MAX_ANALYSIS_HOP_MS {
        return Err(format!(
            "the analysis stride must be between 1 and {MAX_ANALYSIS_HOP_MS} milliseconds"
        ));
    }
    if settings.oversample == 0 || settings.oversample > MAX_OVERSAMPLE {
        return Err(format!(
            "the oversampling factor must be between 1 and {MAX_OVERSAMPLE}"
        ));
    }
    if settings.peak_kernel_half == 0 || settings.peak_kernel_half > MAX_PEAK_KERNEL_HALF {
        return Err(format!(
            "the true-peak kernel half length must be between 1 and {MAX_PEAK_KERNEL_HALF}"
        ));
    }
    if !(0.0..=MAX_PEAK_KERNEL_WINDOW).contains(&settings.peak_kernel_window) {
        return Err(format!(
            "the true-peak kernel window must be between 0 and {MAX_PEAK_KERNEL_WINDOW}"
        ));
    }
    if settings.absolute_gate_lu > MAX_ABSOLUTE_GATE {
        return Err(format!(
            "the absolute gate must sit at or below {MAX_ABSOLUTE_GATE} loudness units"
        ));
    }
    if !(0.0..=MAX_RELATIVE_GATE).contains(&settings.relative_gate_lu) {
        return Err(format!(
            "the relative gate step must be between 0 and {MAX_RELATIVE_GATE} loudness units"
        ));
    }
    if !(0.0..100.0).contains(&settings.range_low_percentile)
        || !(0.0..100.0).contains(&settings.range_high_percentile)
    {
        return Err("the loudness-range percentiles must sit between 0 and 100".to_string());
    }
    if settings.range_low_percentile >= settings.range_high_percentile {
        return Err(
            "the loudness-range low percentile must sit below the high percentile".to_string(),
        );
    }
    Ok(())
}

/// Measure one programme from its interleaved samples.
pub fn measure(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    settings: &MeasureSettings,
    workers: usize,
) -> R<Measurement> {
    if sample_rate < 8000 {
        return Err(format!(
            "a sample rate of {sample_rate} hertz is too low to measure"
        ));
    }
    check_measure_settings(settings)?;
    let planes = weighted_planes(samples, channels, sample_rate, workers)?;
    let peaks = peaks_of(samples, channels, settings);
    measure_planes(&planes, channels, sample_rate, settings, peaks)
}

// ---------------------------------------------------------------------------
// The limiter and the range shaping
// ---------------------------------------------------------------------------

/// How the limiter and the range shaping run. Every field is a request field.
#[derive(Debug, Clone)]
pub struct ProcessSettings {
    pub limit: bool,
    pub ceiling_db: f64,
    pub attack_ms: f64,
    pub release_ms: f64,
    pub lookahead_ms: f64,
    pub shape_range: bool,
    pub target_range_lu: f64,
    pub dynamics_ratio: f64,
    pub oversample: usize,
    pub peak_kernel_half: usize,
    pub peak_kernel_window: f64,
}

impl Default for ProcessSettings {
    fn default() -> Self {
        Self {
            limit: true,
            ceiling_db: -1.0,
            attack_ms: 5.0,
            release_ms: 50.0,
            lookahead_ms: 10.0,
            shape_range: false,
            target_range_lu: 0.0,
            dynamics_ratio: 2.0,
            oversample: 4,
            peak_kernel_half: 8,
            peak_kernel_window: 8.5,
        }
    }
}

/// What the ceiling stage did to one programme.
#[derive(Debug, Clone, Copy)]
struct CeilingReceipt {
    /// The gain the envelope follower settled on, as a decibel reading.
    reduction_db: f64,
    /// The static correction the follower could not make, as a decibel reading.
    trim_db: f64,
}

/// The one-pole coefficient of an envelope follower at one time constant.
fn follower_coefficient(sample_rate: u32, milliseconds: f64) -> f64 {
    if milliseconds <= 0.0 {
        return 1.0;
    }
    let frames = (sample_rate as f64 * milliseconds) / 1000.0;
    (-1.0 / frames).exp()
}

/// Split one interleaved programme into its channel planes.
fn split_planes(samples: &[f32], channels: usize) -> Vec<Vec<f64>> {
    (0..channels)
        .map(|channel| {
            samples
                .iter()
                .skip(channel)
                .step_by(channels)
                .map(|value| f64::from(*value))
                .collect()
        })
        .collect()
}

/// Narrow a loudness range toward a requested range with a downward-only
/// dynamics stage.
///
/// The stage reads the short-term loudness of the programme, takes the spread
/// between its lower and upper percentiles, and attenuates everything above the
/// lower percentile by the share of the spread the request asks to remove. The
/// attenuation is carried by an envelope follower so the changes are smooth and
/// no silence is ever amplified.
fn shape_range(
    power: &[f64],
    sample_rate: u32,
    settings: &ProcessSettings,
    measurement: &MeasureSettings,
    current_range: Option<f64>,
) -> R<(Vec<f64>, Option<f64>)> {
    let Some(current) = current_range else {
        return Ok((Vec::new(), None));
    };
    if !settings.shape_range || settings.target_range_lu <= 0.0 || current <= settings.target_range_lu
    {
        return Ok((Vec::new(), None));
    }
    let distribution = short_term_distribution(power, measurement, sample_rate);
    if distribution.is_empty() {
        return Ok((Vec::new(), None));
    }
    let Some(low) = percentile(&distribution, measurement.range_low_percentile) else {
        return Ok((Vec::new(), None));
    };
    let ratio = (current / settings.target_range_lu).clamp(1.0, MAX_DYNAMICS_RATIO);
    let depth = 1.0 - 1.0 / ratio;

    // One gain per frame, read from the short-term loudness that covers it.
    let short_term = ((sample_rate as u64 * measurement.short_term_ms) / 1000).max(1) as usize;
    let hop = ((sample_rate as u64 * measurement.hop_ms) / 1000).max(1) as usize;
    let mut gains = vec![1.0f64; power.len()];
    let mut index = 0usize;
    for (frame, gain) in gains.iter_mut().enumerate() {
        while index + 1 < distribution.len() && (index + 1) * hop + short_term <= frame + short_term
        {
            index += 1;
        }
        let loudness = distribution[index.min(distribution.len() - 1)];
        let excess = (loudness - low).max(0.0);
        *gain = (-excess * depth / 20.0).exp();
    }
    // Smooth the gain so the stage reads as one continuous change.
    let attack = follower_coefficient(sample_rate, settings.attack_ms.max(1.0));
    let release = follower_coefficient(sample_rate, settings.release_ms.max(1.0));
    let mut smoothed = gains[0];
    let mut carried = Vec::with_capacity(gains.len());
    for gain in gains {
        let coefficient = if gain < smoothed { attack } else { release };
        smoothed = coefficient * smoothed + (1.0 - coefficient) * gain;
        carried.push(smoothed);
    }
    Ok((carried, Some(ratio)))
}

/// Hold one programme under a true-peak ceiling with a look-ahead limiter.
///
/// The envelope of the continuous signal is read ahead by the look-ahead time,
/// so the attenuation is already in place when the peak arrives. The envelope
/// follower decides how fast the attenuation falls and recovers, and a final
/// static correction guarantees the ceiling even when the follower cannot fall
/// fast enough for one peak.
fn limit_to_ceiling(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    settings: &ProcessSettings,
    measurement: &MeasureSettings,
) -> R<(Vec<f32>, CeilingReceipt)> {
    let ceiling = amplitude_of(settings.ceiling_db);
    let planes = split_planes(samples, channels);
    let kernel = interpolation_kernel(
        measurement.oversample,
        measurement.peak_kernel_half,
        measurement.peak_kernel_window,
    );
    let envelope = true_peak_envelope(&planes, channels, &kernel);
    let lookahead = ((sample_rate as f64 * settings.lookahead_ms) / 1000.0).round() as usize;
    let attack = follower_coefficient(sample_rate, settings.attack_ms.max(0.01));
    let release = follower_coefficient(sample_rate, settings.release_ms.max(0.01));

    // One gain per frame, applied to every channel of that frame, so the
    // envelope and the attenuation it produces share one resolution. The
    // follower starts at the attenuation the programme's own greatest
    // envelope demands: a peak arriving before the follower could fall from
    // unity would otherwise escape and the static correction below would
    // take that escape out of the whole programme.
    let frames = samples.len() / channels;
    let greatest = envelope.iter().copied().fold(0.0f64, f64::max);
    let mut gain = if greatest > ceiling && greatest > 0.0 {
        ceiling / greatest
    } else {
        1.0
    };
    let mut limited = Vec::with_capacity(samples.len());
    for frame in 0..frames {
        // The greatest envelope the look-ahead window will see.
        let end = (frame + lookahead).min(envelope.len());
        let mut demand = envelope[frame];
        for slot in envelope[frame..end].iter() {
            if *slot > demand {
                demand = *slot;
            }
        }
        let required = if demand > ceiling && demand > 0.0 {
            ceiling / demand
        } else {
            1.0
        };
        let coefficient = if required < gain { attack } else { release };
        gain = coefficient * gain + (1.0 - coefficient) * required;
        for channel in 0..channels {
            limited.push(samples[frame * channels + channel] * gain as f32);
        }
    }

    // The static correction: whatever the follower let through, take out of the
    // whole programme so the delivered peak cannot cross the ceiling.
    let mut peak = 0.0f64;
    for value in limited.iter() {
        peak = peak.max(f64::from(*value).abs());
    }
    let trim = if peak > ceiling && peak > 0.0 {
        ceiling / peak
    } else {
        1.0
    };
    if trim < 1.0 {
        for value in limited.iter_mut() {
            *value *= trim as f32;
        }
    }
    let receipt = CeilingReceipt {
        reduction_db: if gain.is_finite() && gain > 0.0 {
            -20.0 * gain.log10()
        } else {
            0.0
        },
        trim_db: if trim < 1.0 { -20.0 * trim.log10() } else { 0.0 },
    };
    Ok((limited, receipt))
}

// ---------------------------------------------------------------------------
// The two-pass normalizer
// ---------------------------------------------------------------------------

/// What one pass of the normalizer did.
#[derive(Debug, Clone)]
pub struct PassRecord {
    pub pass: usize,
    pub gain_db: f64,
    pub integrated_lufs: Option<f64>,
    pub true_peak_dbtp: f64,
    pub range_lu: Option<f64>,
}

/// What one file became.
#[derive(Debug, Clone)]
pub struct FileResult {
    pub source: PathBuf,
    pub output: Option<PathBuf>,
    pub track: usize,
    pub channels: usize,
    pub sample_rate: u32,
    pub before: Measurement,
    pub after: Measurement,
    pub gain_db: f64,
    pub passes: Vec<PassRecord>,
    pub limited: bool,
    pub limiter_reduction_db: f64,
    pub ceiling_trim_db: f64,
    pub range_ratio: Option<f64>,
    pub warnings: Vec<String>,
}

impl Measurement {
    fn to_json(&self) -> Value {
        json!({
            "integrated_lufs": self.integrated_lufs,
            "range_lu": self.range_lu,
            "max_momentary_lufs": self.max_momentary_lufs,
            "max_short_term_lufs": self.max_short_term_lufs,
            "true_peak_dbtp": self.true_peak_dbtp,
            "sample_peak_dbfs": self.sample_peak_dbfs,
            "seconds": self.seconds,
            "blocks": self.blocks,
            "gated_blocks": self.gated_blocks,
        })
    }
}

impl FileResult {
    fn to_json(&self) -> Value {
        json!({
            "source": self.source.display().to_string(),
            "output": self.output.as_ref().map(|path| path.display().to_string()),
            "track": self.track,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "seconds": self.before.seconds,
            "measured_lufs": self.before.integrated_lufs,
            "output_lufs": self.after.integrated_lufs,
            "applied_gain_db": self.gain_db,
            "true_peak_before_dbtp": self.before.true_peak_dbtp,
            "true_peak_after_dbtp": self.after.true_peak_dbtp,
            "range_before_lu": self.before.range_lu,
            "range_after_lu": self.after.range_lu,
            "max_momentary_lufs": self.after.max_momentary_lufs,
            "max_short_term_lufs": self.after.max_short_term_lufs,
            "passes": self.passes.len(),
            "pass_log": self.passes.iter().map(|pass| json!({
                "pass": pass.pass,
                "gain_db": pass.gain_db,
                "integrated_lufs": pass.integrated_lufs,
                "true_peak_dbtp": pass.true_peak_dbtp,
                "range_lu": pass.range_lu,
            })).collect::<Vec<_>>(),
            "limited": self.limited,
            "limiter_reduction_db": self.limiter_reduction_db,
            "ceiling_trim_db": self.ceiling_trim_db,
            "range_ratio": self.range_ratio,
            "before": self.before.to_json(),
            "after": self.after.to_json(),
            "warnings": self.warnings,
        })
    }
}

/// Everything one request asked for.
#[derive(Debug, Clone)]
pub struct Request {
    pub sources: Vec<PathBuf>,
    pub output: Option<PathBuf>,
    pub output_directory: Option<PathBuf>,
    pub report: Option<PathBuf>,
    pub name_template: String,
    pub profile: String,
    pub track: Option<usize>,
    pub downmix: bool,
    pub format: Option<String>,
    pub bitrate_kbps: u32,
    pub overwrite: bool,
    pub strip_metadata: bool,
    pub workers: usize,
    pub yolo: bool,
    pub measure: MeasureSettings,
    pub process: ProcessSettings,
    pub target_lufs: f64,
    pub tolerance_lu: f64,
    pub max_passes: usize,
}

/// The loudness a profile asks for, or the one the request names.
fn resolve_loudness(profile: &str, named: Option<f64>) -> R<f64> {
    if let Some(value) = named {
        if !value.is_finite() || value.abs() > MAX_TARGET_LOUDNESS {
            return Err(format!(
                "the target loudness must be a number within {MAX_TARGET_LOUDNESS} loudness units"
            ));
        }
        return Ok(value);
    }
    profile_loudness(profile).ok_or_else(|| {
        format!(
            "the {profile} profile carries no target loudness, so the request must name target_lufs"
        )
    })
}

/// The true-peak ceiling a profile asks for, or the one the request names.
fn resolve_ceiling(profile: &str, named: Option<f64>) -> R<f64> {
    if let Some(value) = named {
        if !value.is_finite() || value.abs() > MAX_CEILING {
            return Err(format!(
                "the true-peak ceiling must be a number within {MAX_CEILING} decibels"
            ));
        }
        return Ok(value);
    }
    profile_ceiling(profile).ok_or_else(|| {
        format!(
            "the {profile} profile carries no true-peak ceiling, so the request must name ceiling_db"
        )
    })
}

/// Collapse a multichannel soundtrack to two channels with the standard
/// centre-attenuated fold-down.
fn downmix(samples: &[f32], channels: usize) -> Vec<f32> {
    if channels <= 2 {
        return samples.to_vec();
    }
    let frames = samples.len() / channels;
    let share = 1.0 / 2.0f64.sqrt();
    let mut out = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let left = f64::from(samples[frame * channels]);
        let right = f64::from(samples[frame * channels + 1]);
        let centre = if channels >= 3 {
            f64::from(samples[frame * channels + 2])
        } else {
            0.0
        };
        let mut surround = 0.0;
        let mut count = 0usize;
        for channel in 3..channels {
            surround += f64::from(samples[frame * channels + channel]);
            count += 1;
        }
        let surround = if count == 0 { 0.0 } else { surround / count as f64 };
        out.push((left + share * centre + share * surround) as f32);
        out.push((right + share * centre + share * surround) as f32);
    }
    out
}

/// One normalizing pass over one programme: apply the gain, narrow the range
/// when the request asks, hold the ceiling, and measure what came out. The
/// measurement that comes back describes the file the stage wrote, not the gain
/// alone, so the audit report can be read against the delivered audio.
fn normalize_once(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    gain_db: f64,
    request: &Request,
    workers: usize,
) -> R<(Vec<f32>, Measurement, CeilingReceipt, Option<f64>)> {
    let gain = amplitude_of(gain_db) as f32;
    let boosted: Vec<f32> = if (f64::from(gain) - 1.0).abs() < f64::EPSILON {
        samples.to_vec()
    } else {
        samples.iter().map(|value| *value * gain).collect()
    };
    let planes = weighted_planes(&boosted, channels, sample_rate, workers)?;
    let weights = measurement_weights(channels);
    let power = frame_power(&planes, &weights);
    let peaks = peaks_of(&boosted, channels, &request.measure);
    let boosted_reading =
        measure_planes(&planes, channels, sample_rate, &request.measure, peaks)?;

    let (shaped, ratio) = shape_range(
        &power,
        sample_rate,
        &request.process,
        &request.measure,
        boosted_reading.range_lu,
    )?;
    let (working, receipt) = if !shaped.is_empty() {
        let mut mixed = boosted.clone();
        for (frame, gain) in shaped.iter().enumerate() {
            for channel in 0..channels {
                let index = frame * channels + channel;
                if index < mixed.len() {
                    mixed[index] *= *gain as f32;
                }
            }
        }
        limit_to_ceiling(&mixed, channels, sample_rate, &request.process, &request.measure)?
    } else if request.process.limit {
        limit_to_ceiling(&boosted, channels, sample_rate, &request.process, &request.measure)?
    } else {
        (
            boosted.clone(),
            CeilingReceipt {
                reduction_db: 0.0,
                trim_db: 0.0,
            },
        )
    };

    let delivered_planes = weighted_planes(&working, channels, sample_rate, workers)?;
    let delivered_peaks = peaks_of(&working, channels, &request.measure);
    let delivered =
        measure_planes(&delivered_planes, channels, sample_rate, &request.measure, delivered_peaks)?;
    Ok((working, delivered, receipt, ratio))
}

/// Run the two-pass loop over one programme until it sits inside the requested
/// tolerance or the pass budget runs out.
fn normalize_programme(
    samples: &[f32],
    channels: usize,
    sample_rate: u32,
    request: &Request,
    workers: usize,
) -> R<(FileResult, Vec<f32>)> {
    let before = measure(samples, channels, sample_rate, &request.measure, workers)?;
    let integrated = before.integrated_lufs.ok_or_else(|| {
        "the programme is silent, so no loudness target can be reached".to_string()
    })?;
    let mut gain_db = request.target_lufs - integrated;
    let mut passes: Vec<PassRecord> = Vec::new();
    let mut working = samples.to_vec();
    let mut measured = before.clone();
    let mut receipt = CeilingReceipt {
        reduction_db: 0.0,
        trim_db: 0.0,
    };
    let mut ratio = None;
    let mut warnings: Vec<String> = Vec::new();
    let mut previous_error = f64::INFINITY;
    let mut ceiling_bound = false;

    for pass in 1..=request.max_passes {
        let (next, pass_measured, pass_receipt, pass_ratio) =
            normalize_once(samples, channels, sample_rate, gain_db, request, workers)?;
        working = next;
        measured = pass_measured.clone();
        receipt = pass_receipt;
        if pass_ratio.is_some() {
            ratio = pass_ratio;
        }
        passes.push(PassRecord {
            pass,
            gain_db,
            integrated_lufs: pass_measured.integrated_lufs,
            true_peak_dbtp: pass_measured.true_peak_dbtp,
            range_lu: pass_measured.range_lu,
        });
        let Some(current) = pass_measured.integrated_lufs else {
            break;
        };
        let error = request.target_lufs - current;
        if error.abs() <= request.tolerance_lu {
            break;
        }
        let next_gain = gain_db + error;
        if (next_gain - gain_db).abs() < 1e-6 {
            break;
        }
        // A programme whose true peak already sits on the ceiling cannot be
        // made louder by asking for more gain: the limiter takes the whole
        // request back. Detect that instead of spending the pass budget on it.
        if pass > 1 && error.abs() >= previous_error - 1e-6 {
            ceiling_bound = true;
            break;
        }
        previous_error = error.abs();
        gain_db = next_gain;
    }

    if ceiling_bound {
        warnings.push(format!(
            "the programme is peak limited at the {:.2} dBTP ceiling, so the {:.2} LUFS \
             target is out of reach and the delivered loudness is {:.2} LUFS",
            request.process.ceiling_db,
            request.target_lufs,
            measured.integrated_lufs.unwrap_or(f64::NAN)
        ));
    }

    let result = FileResult {
        source: PathBuf::new(),
        output: None,
        track: 0,
        channels,
        sample_rate,
        before,
        after: measured,
        gain_db,
        passes,
        limited: request.process.limit,
        limiter_reduction_db: receipt.reduction_db,
        ceiling_trim_db: receipt.trim_db,
        range_ratio: ratio,
        warnings,
    };
    Ok((result, working))
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// Every field the operation reads, in the order the panel lists them.
pub const FIELDS: &[&str] = &[
    "source",
    "sources",
    "output",
    "output_directory",
    "report",
    "name_template",
    "profile",
    "track",
    "downmix",
    "format",
    "bitrate_kbps",
    "overwrite",
    "strip_metadata",
    "workers",
    "yolo",
    "target_lufs",
    "target_range_lu",
    "ceiling_db",
    "tolerance_lu",
    "max_passes",
    "oversample",
    "peak_kernel_half",
    "peak_kernel_window",
    "momentary_ms",
    "short_term_ms",
    "hop_ms",
    "absolute_gate_lu",
    "relative_gate_lu",
    "range_low_percentile",
    "range_high_percentile",
    "limit",
    "attack_ms",
    "release_ms",
    "lookahead_ms",
    "shape_range",
    "dynamics_ratio",
];

/// The fields a saved settings document may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "profile",
    "target_lufs",
    "target_range_lu",
    "ceiling_db",
    "tolerance_lu",
    "max_passes",
    "oversample",
    "peak_kernel_half",
    "peak_kernel_window",
    "momentary_ms",
    "short_term_ms",
    "hop_ms",
    "absolute_gate_lu",
    "relative_gate_lu",
    "range_low_percentile",
    "range_high_percentile",
    "limit",
    "attack_ms",
    "release_ms",
    "lookahead_ms",
    "shape_range",
    "dynamics_ratio",
    "format",
    "bitrate_kbps",
    "downmix",
    "overwrite",
    "strip_metadata",
    "workers",
    "yolo",
    "name_template",
];

/// The field a request carries as text, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            if text.trim().is_empty() {
                Err(format!("{key} carries empty text"))
            } else if text.chars().any(char::is_control) {
                Err(format!("{key} carries a control character"))
            } else {
                Ok(Some(text.clone()))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not text")),
    }
}

/// The field a request carries as a path, when it carries one.
fn path_of(input: &Value, key: &str) -> R<Option<PathBuf>> {
    Ok(text_of(input, key)?.map(PathBuf::from))
}

/// The field a request carries as a number, when it carries one.
fn number_of(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} carries a number that is not finite")),
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
}

/// The field a request carries as a whole number, when it carries one.
fn count_of(input: &Value, key: &str) -> R<Option<u64>> {
    Ok(number_of(input, key)?
        .map(|value| {
            if value < 0.0 {
                Err(format!("{key} carries {value}, which is negative"))
            } else {
                Ok(value.round() as u64)
            }
        })
        .transpose()?)
}

/// The field a request carries as a flag, when it carries one.
fn flag_of(input: &Value, key: &str, fallback: bool) -> R<bool> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(fallback),
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(value) => Err(format!("{key} carries {value}, which is not a flag")),
    }
}

/// Refuse any key the operation does not read, naming every offending key.
fn refuse_unknown_keys(input: &Value) -> R<()> {
    let Some(map) = input.as_object() else {
        return Err("the request is not a JSON object".to_string());
    };
    let mut unknown = map
        .keys()
        .map(String::as_str)
        .filter(|key| !FIELDS.contains(key))
        .collect::<Vec<_>>();
    if unknown.is_empty() {
        return Ok(());
    }
    unknown.sort_unstable();
    Err(format!(
        "Unknown loudness_normalizer field {}. It reads {}.",
        unknown.join(", "),
        FIELDS.join(", ")
    ))
}

/// Refuse a path that climbs out of its own directory, so a request cannot
/// reach outside the tree it names.
fn refuse_traversal(path: &Path, subject: &str) -> R<()> {
    crate::audio_io::refuse_parent_dir_segments(path, subject)
}

/// Read the request into a complete configuration.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;
    let profile = text_of(input, "profile")?.unwrap_or_else(|| PROFILE_EBU_R128.to_owned());
    if !PROFILES.contains(&profile.as_str()) {
        return Err(format!(
            "Unknown profile {profile:?}. It reads {}.",
            PROFILES.join(", ")
        ));
    }
    let mut sources = Vec::new();
    if let Some(text) = text_of(input, "source")? {
        sources.push(PathBuf::from(text));
    }
    if let Some(Value::Array(entries)) = input.get("sources") {
        for entry in entries {
            let text = entry.as_str().ok_or_else(|| {
                "the sources list carries an entry that is not a path".to_string()
            })?;
            sources.push(PathBuf::from(text));
        }
    }
    if sources.is_empty() {
        return Err("the request carries no source".to_string());
    }
    if sources.len() > MAX_SOURCES {
        return Err(format!(
            "the request carries {} sources, and the batch reads at most {MAX_SOURCES}",
            sources.len()
        ));
    }
    let output = path_of(input, "output")?;
    let output_directory = path_of(input, "output_directory")?;
    if output.is_some() && output_directory.is_some() {
        return Err("the request carries both output and output_directory".to_string());
    }
    if output.is_none() && output_directory.is_none() && sources.len() > 1 {
        return Err(
            "a batch of several sources needs output_directory, or one output for one source"
                .to_string(),
        );
    }
    let name_template = text_of(input, "name_template")?.unwrap_or_else(|| "{name}".to_owned());
    let target_lufs = resolve_loudness(&profile, number_of(input, "target_lufs")?)?;
    let ceiling_db = resolve_ceiling(&profile, number_of(input, "ceiling_db")?)?;
    let tolerance_lu = number_of(input, "tolerance_lu")?.unwrap_or(0.5);
    if !(0.0..=MAX_TOLERANCE).contains(&tolerance_lu) {
        return Err(format!(
            "the tolerance must be a number between 0 and {MAX_TOLERANCE} loudness units"
        ));
    }
    let max_passes = count_of(input, "max_passes")?.unwrap_or(8) as usize;
    if max_passes == 0 || max_passes as u64 > MAX_PASSES {
        return Err(format!(
            "the pass budget must be between 1 and {MAX_PASSES}"
        ));
    }
    let mut measure = MeasureSettings::default();
    if let Some(value) = count_of(input, "momentary_ms")? {
        measure.momentary_ms = value;
    }
    if let Some(value) = count_of(input, "short_term_ms")? {
        measure.short_term_ms = value;
    }
    if let Some(value) = count_of(input, "hop_ms")? {
        measure.hop_ms = value;
    }
    if let Some(value) = number_of(input, "absolute_gate_lu")? {
        measure.absolute_gate_lu = value;
    }
    if let Some(value) = number_of(input, "relative_gate_lu")? {
        measure.relative_gate_lu = value;
    }
    if let Some(value) = number_of(input, "range_low_percentile")? {
        measure.range_low_percentile = value;
    }
    if let Some(value) = number_of(input, "range_high_percentile")? {
        measure.range_high_percentile = value;
    }
    check_measure_settings(&measure)?;
    let mut process = ProcessSettings::default();
    process.ceiling_db = ceiling_db;
    process.limit = flag_of(input, "limit", true)?;
    if let Some(value) = number_of(input, "attack_ms")? {
        if !(0.0..=MAX_LIMITER_MS).contains(&value) {
            return Err(format!(
                "the limiter attack must be between 0 and {MAX_LIMITER_MS} milliseconds"
            ));
        }
        process.attack_ms = value;
    }
    if let Some(value) = number_of(input, "release_ms")? {
        if !(0.0..=MAX_LIMITER_MS).contains(&value) {
            return Err(format!(
                "the limiter release must be between 0 and {MAX_LIMITER_MS} milliseconds"
            ));
        }
        process.release_ms = value;
    }
    if let Some(value) = number_of(input, "lookahead_ms")? {
        if !(0.0..=MAX_LIMITER_MS).contains(&value) {
            return Err(format!(
                "the limiter look-ahead must be between 0 and {MAX_LIMITER_MS} milliseconds"
            ));
        }
        process.lookahead_ms = value;
    }
    process.shape_range = flag_of(input, "shape_range", false)?;
    if let Some(value) = number_of(input, "target_range_lu")? {
        if !(0.0..=MAX_TARGET_RANGE).contains(&value) {
            return Err(format!(
                "the loudness-range target must be between 0 and {MAX_TARGET_RANGE} loudness units"
            ));
        }
        process.target_range_lu = value;
        if process.target_range_lu > 0.0 {
            process.shape_range = true;
        }
    }
    if let Some(value) = number_of(input, "dynamics_ratio")? {
        if !(1.0..=MAX_DYNAMICS_RATIO).contains(&value) {
            return Err(format!(
                "the dynamics ratio must be between 1 and {MAX_DYNAMICS_RATIO}"
            ));
        }
        process.dynamics_ratio = value;
    }
    if let Some(value) = count_of(input, "oversample")? {
        if value == 0 || value as usize > MAX_OVERSAMPLE {
            return Err(format!(
                "the oversampling factor must be between 1 and {MAX_OVERSAMPLE}"
            ));
        }
        process.oversample = value as usize;
        measure.oversample = value as usize;
    }
    if let Some(value) = count_of(input, "peak_kernel_half")? {
        if value == 0 || value as usize > MAX_PEAK_KERNEL_HALF {
            return Err(format!(
                "the true-peak kernel half length must be between 1 and {MAX_PEAK_KERNEL_HALF}"
            ));
        }
        process.peak_kernel_half = value as usize;
        measure.peak_kernel_half = value as usize;
    }
    if let Some(value) = number_of(input, "peak_kernel_window")? {
        if !(0.0..=MAX_PEAK_KERNEL_WINDOW).contains(&value) {
            return Err(format!(
                "the true-peak kernel window must be between 0 and {MAX_PEAK_KERNEL_WINDOW}"
            ));
        }
        process.peak_kernel_window = value;
        measure.peak_kernel_window = value;
    }
    let mut workers = count_of(input, "workers")?.unwrap_or(0) as usize;
    if workers > MAX_WORKERS {
        return Err(format!(
            "the worker count must be between 0 and {MAX_WORKERS}, where 0 asks for the whole machine"
        ));
    }
    let yolo = flag_of(input, "yolo", false)?;
    if yolo {
        workers = 0;
    }
    let track = count_of(input, "track")?.map(|value| value as usize);
    Ok(Request {
        sources,
        output,
        output_directory,
        report: path_of(input, "report")?,
        name_template,
        profile,
        track,
        downmix: flag_of(input, "downmix", false)?,
        format: text_of(input, "format")?,
        bitrate_kbps: count_of(input, "bitrate_kbps")?.unwrap_or(0) as u32,
        overwrite: flag_of(input, "overwrite", false)?,
        strip_metadata: flag_of(input, "strip_metadata", true)?,
        workers,
        yolo,
        measure,
        process,
        target_lufs,
        tolerance_lu,
        max_passes,
    })
}

/// The output path one source becomes.
fn output_for(source: &Path, request: &Request) -> R<PathBuf> {
    if request.sources.len() == 1 {
        if let Some(output) = &request.output {
            return Ok(output.clone());
        }
    }
    let directory = request
        .output_directory
        .as_ref()
        .ok_or_else(|| "the batch carries no output directory".to_string())?;
    let stem = source
        .file_stem()
        .and_then(|value| value.to_str())
        .ok_or_else(|| format!("{} carries no file name", source.display()))?;
    let extension = source
        .extension()
        .and_then(|value| value.to_str())
        .unwrap_or("wav");
    let name = request.name_template.replace("{name}", stem);
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!(
            "the name template renders {name:?} for {}, which is not one file name",
            source.display()
        ));
    }
    Ok(directory.join(format!("{name}.{extension}")))
}

/// Write the audit report as one JSON document.
fn write_report(path: &Path, document: &Value) -> R<()> {
    refuse_traversal(path, "report")?;
    if path.exists() || path.symlink_metadata().is_ok() {
        return Err(format!(
            "the report must be a new path: {} already exists or is a dangling symlink",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create the report directory: {e}"))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(document).map_err(|e| e.to_string())?;
    std::fs::write(path, bytes).map_err(|e| format!("Cannot write the report: {e}"))?;
    Ok(())
}

/// Normalize every source one request names and assemble the audit report.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let mut outputs = Vec::with_capacity(request.sources.len());
    for source in &request.sources {
        refuse_traversal(source, "source")?;
        let output = output_for(source, &request)?;
        refuse_traversal(&output, "output")?;
        outputs.push(output);
    }
    // Two sources must never land on one path, and no output may be a source.
    let mut seen = std::collections::BTreeSet::new();
    for (index, output) in outputs.iter().enumerate() {
        let key = std::fs::canonicalize(output).unwrap_or_else(|_| output.clone());
        if !seen.insert(key.clone()) {
            return Err(format!(
                "two sources land on the same output: {}",
                output.display()
            ));
        }
        if let Some(source) = request.sources.get(index) {
            let source_key = std::fs::canonicalize(source).unwrap_or_else(|_| source.clone());
            if source_key == key {
                return Err(format!(
                    "the output of {} is the source itself",
                    source.display()
                ));
            }
        }
    }

    let workers = request.workers;
    let mut results: Vec<Value> = Vec::with_capacity(request.sources.len());
    let mut written = 0usize;
    let mut failed = 0usize;
    for (index, source) in request.sources.iter().enumerate() {
        let output = &outputs[index];
        let entry = match normalize_source(source, output, &request, workers) {
            Ok(result) => {
                written += 1;
                result
            }
            Err(error) => {
                failed += 1;
                json!({
                    "source": source.display().to_string(),
                    "output": output.display().to_string(),
                    "error": error,
                })
            }
        };
        results.push(entry);
    }

    let document = json!({
        "operation": "loudness_normalizer",
        "profile": request.profile,
        "target_lufs": request.target_lufs,
        "target_range_lu": request.process.target_range_lu,
        "ceiling_db": request.process.ceiling_db,
        "tolerance_lu": request.tolerance_lu,
        "oversample": request.measure.oversample,
        "workers": workers,
        "yolo": request.yolo,
        "files": results,
        "summary": {
            "sources": request.sources.len(),
            "written": written,
            "failed": failed,
        },
    });
    if let Some(path) = &request.report {
        write_report(path, &document)?;
    }
    Ok(document)
}

/// Read, normalize and write one source.
fn normalize_source(
    source: &Path,
    output: &Path,
    request: &Request,
    workers: usize,
) -> R<Value> {
    let program = crate::audio_io::read_media(source)?;
    let mut tracks = program.audio.clone();
    if tracks.is_empty() {
        return Err(format!("{} carries no audio track", source.display()));
    }
    let index = request.track.unwrap_or(0);
    if index >= tracks.len() {
        return Err(format!(
            "{} carries {} audio tracks, so track {index} does not exist",
            source.display(),
            tracks.len()
        ));
    }
    let track = tracks.remove(index);
    let (samples, channels) = if request.downmix && track.channels > 2 {
        (downmix(&track.samples, track.channels), 2)
    } else {
        (track.samples.clone(), track.channels)
    };
    let (mut result, working) =
        normalize_programme(&samples, channels, track.sample_rate, request, workers)?;
    result.source = source.to_path_buf();
    result.output = Some(output.to_path_buf());
    result.track = index;

    let mut normalized =
        crate::audio_mastering::Soundtrack::new(track.sample_rate, channels, working);
    normalized.language = track.language;
    // A request that strips metadata leaves the track with no descriptive text
    // at all, so an encoder string cannot travel into the delivery.
    normalized.name = if request.strip_metadata {
        String::new()
    } else {
        track.name.clone()
    };
    let mut replacement = crate::audio_io::MediaProgram::audio_only(vec![normalized]);
    // Carry the picture through unchanged so a video source stays a video
    // source and only its sound is normalized.
    replacement.video_compressed = program.video_compressed.clone();
    replacement.video_decoded = program.video_decoded.clone();

    if request.overwrite && output.exists() {
        std::fs::remove_file(output).map_err(|e| format!("Cannot replace the output: {e}"))?;
    }
    let receipt = crate::audio_io::write_media(
        output,
        &replacement,
        request.format.as_deref(),
        request.bitrate_kbps,
    )?;
    result.warnings.push(format!(
        "wrote {} audio track(s) as {}",
        receipt.audio_tracks,
        receipt.format.extension()
    ));
    Ok(result.to_json())
}

/// Refuse a saved settings document that names a field the operation does not
/// read, or a value the operation would refuse at run time.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown loudness_normalizer field {key:?}"));
        }
        if value.is_null() {
            return Err(format!("The loudness_normalizer field {key:?} carries null"));
        }
    }
    // A saved document carries no source of its own: every request supplies
    // one. Probe the document with a placeholder source so each saved value
    // still passes the very rules the engine applies at run time.
    let mut probe = serde_json::Map::new();
    probe.insert("source".into(), json!("saved-default-probe"));
    for (key, value) in values {
        probe.insert(key.clone(), value.clone());
    }
    let probe = Value::Object(probe);
    request_of(&probe).map(|_| ())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tone long enough for the filter and the gate to settle and for the
    /// measurement to be meaningful.
    fn tone(
        seconds: f64,
        sample_rate: u32,
        channels: usize,
        frequency: f64,
        amplitude: f64,
    ) -> Vec<f32> {
        let frames = (seconds * sample_rate as f64) as usize;
        let mut out = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let value = amplitude * (2.0 * PI * frequency * frame as f64 / sample_rate as f64).sin();
            for _ in 0..channels {
                out.push(value as f32);
            }
        }
        out
    }

    #[test]
    fn the_published_coefficients_reproduce_the_forty_eight_kilohertz_pair() {
        let shelf = shelf_coefficients(48000.0);
        for (derived, published) in shelf.iter().zip(PUBLISHED_SHELF.iter()) {
            assert!(
                (derived - published).abs() < 0.02,
                "{derived} against {published}"
            );
        }
        let rumble = rumble_coefficients(48000.0);
        for (derived, published) in rumble.iter().zip(PUBLISHED_RUMBLE.iter()) {
            assert!(
                (derived - published).abs() < 0.02,
                "{derived} against {published}"
            );
        }
    }

    #[test]
    fn a_unit_sine_measures_close_to_the_loudness_the_filter_predicts() {
        let samples = tone(4.0, 48000, 2, 997.0, 1.0);
        let measurement = measure(&samples, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        let integrated = measurement.integrated_lufs.expect("a tone measures");
        // A unit-amplitude sine across both fronts reads close to zero loudness
        // units once the weighting offset and the channel sum are applied.
        assert!(
            (-1.5..0.5).contains(&integrated),
            "the tone reads {integrated} loudness units"
        );
        assert!(measurement.true_peak_dbtp > -0.5);
        assert!(measurement.true_peak_dbtp < 0.5);
    }

    #[test]
    fn the_gate_drops_silence_and_keeps_the_programme() {
        let mut samples = tone(1.0, 48000, 2, 997.0, 1.0);
        samples.extend(std::iter::repeat_n(0.0f32, 48000 * 2));
        let measurement = measure(&samples, 2, 48000, &MeasureSettings::default(), 0).unwrap();
        assert!(measurement.gated_blocks < measurement.blocks);
        assert!(measurement.gated_blocks > 0);
    }

    #[test]
    fn the_limiter_holds_the_ceiling() {
        let samples = tone(2.0, 48000, 2, 997.0, 0.9);
        let mut process = ProcessSettings::default();
        process.ceiling_db = -6.0;
        let settings = MeasureSettings::default();
        let (limited, receipt) =
            limit_to_ceiling(&samples, 2, 48000, &process, &settings).unwrap();
        let delivered = peaks_of(&limited, 2, &settings);
        assert!(
            delivered.true_peak_dbtp <= -6.0 + 1e-6,
            "the delivered peak reads {}",
            delivered.true_peak_dbtp
        );
        assert_eq!(limited.len(), samples.len());
        assert!(receipt.reduction_db > 0.0);
    }

    #[test]
    fn the_oversampling_reader_sees_a_peak_between_samples() {
        // A signal whose samples all sit below the ceiling but whose continuous
        // form crosses it between two samples.
        let sample_rate = 48000u32;
        let frequency = sample_rate as f64 / 4.0;
        let frames = 4800;
        let mut samples = Vec::with_capacity(frames * 2);
        for frame in 0..frames {
            let value = 0.7f64
                * (2.0 * PI * frequency * frame as f64 / sample_rate as f64).sin()
                + 0.7 * (2.0 * PI * frequency * 2.0 * frame as f64 / sample_rate as f64).sin();
            samples.push(value as f32);
            samples.push(value as f32);
        }
        let planes = split_planes(&samples, 2);
        let sample_peak = planes
            .iter()
            .flat_map(|plane| plane.iter())
            .fold(0.0f64, |best, value| best.max(value.abs()));
        let kernel = interpolation_kernel(4, 8, 8.5);
        let true_peak = true_peak_amplitude(&planes, 2, &kernel);
        assert!(true_peak >= sample_peak);
    }

    #[test]
    fn a_request_with_an_unknown_field_is_refused_by_name() {
        let input = json!({"source": "/tmp/x.wav", "nonsense": 1});
        let error = request_of(&input).unwrap_err();
        assert!(error.contains("nonsense"), "{error}");
    }

    #[test]
    fn a_profile_supplies_the_targets_it_owns() {
        let input = json!({"source": "/tmp/x.wav", "profile": "atsc_a85"});
        let request = request_of(&input).unwrap();
        assert_eq!(request.target_lufs, -24.0);
        assert_eq!(request.process.ceiling_db, -2.0);
    }

    #[test]
    fn a_custom_profile_must_name_both_targets() {
        let input = json!({"source": "/tmp/x.wav", "profile": "custom"});
        let error = request_of(&input).unwrap_err();
        assert!(error.contains("target_lufs"), "{error}");
    }
}