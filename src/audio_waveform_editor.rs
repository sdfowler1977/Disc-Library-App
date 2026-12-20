//! Non-destructive waveform editing, loudness-aware cleanup and ringtone
//! cutting for the sound the program already holds in memory.
//!
//! Six parts, each usable on its own:
//!
//! 1. *The buffer* — a block of interleaved sound in floating point,
//!    sixteen-bit or twenty-four-bit form, with the conversions that move
//!    between the three without losing a sample.
//! 2. *The edits* — trim, split, join, region selection, copy, paste and
//!    removal, every one of them counted in frames so the cut lands on the
//!    sample and not next to it.
//! 3. *The shaping* — fades in four curves, gain, and the removal of a
//!    direct-current offset.
//! 4. *The levels* — the loudness, the true peak, the sample peak and the
//!    root-mean-square of a region, the normalizations that bring them to a
//!    target, and the silence that is trimmed away.
//! 5. *The history* — every edit goes onto a stack that undoes and redoes it,
//!    so a cut that was not wanted is one keystroke away from being gone.
//! 6. *The ringtone* — the window of a soundtrack that makes the best
//!    ringtone, the frames cut out of an MPEG audio source, and the container
//!    the finished ringtone is written in.
//!
//! Nothing here reaches outside the process. The maths is plain floating
//! point over the samples already in memory, the channels of a region are
//! worked on at the same time on separate cores and the results are put back
//! in order, so the answer does not depend on how many cores the machine has.
//! The source material is never written over: an edit produces a new block
//! and the block the program started with is still there to undo back to.
//!
//! The loudness measurement follows the published recommendation: the
//! K-weighting of the broadcast recommendation, the two-stage gating of the
//! integrated loudness and the four-times oversampled peak of the true-peak
//! method. A peak that sits between two samples is a peak the sample peak
//! never sees, and the reconstruction between the samples is what finds it.

use std::path::Path;
use std::time::Duration;

/// The result of an operation the module can refuse.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// The formats and the buffer
// ---------------------------------------------------------------------------

/// The numeric form the samples of a buffer are stored in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SampleFormat {
    /// Floating point samples in the range -1.0 to 1.0.
    Float32,
    /// Signed integer samples in the range -32768 to 32767.
    Int16,
    /// Signed integer samples in the range -8388608 to 8388607.
    Int24,
}

impl SampleFormat {
    /// How many bits one sample of this format carries.
    pub fn bits_per_sample(self) -> u32 {
        match self {
            Self::Float32 => 32,
            Self::Int16 => 16,
            Self::Int24 => 24,
        }
    }

    /// How many units of this format stand for full scale.
    ///
    /// A gain of one leaves a sample where it is in every format, and a
    /// level read in decibels full scale is the sample divided by this
    /// number.
    pub fn full_scale_units(self) -> f64 {
        match self {
            Self::Float32 => 1.0,
            Self::Int16 => 32768.0,
            Self::Int24 => 8388608.0,
        }
    }

    /// How many bytes one sample of this format occupies.
    pub fn bytes_per_sample(self) -> usize {
        (self.bits_per_sample() / 8) as usize
    }

    /// The name the format is known under.
    pub fn name(self) -> &'static str {
        match self {
            Self::Float32 => "float32",
            Self::Int16 => "int16",
            Self::Int24 => "int24",
        }
    }
}

/// A block of interleaved sound held in memory.
///
/// The samples are held in the numeric domain of their own format, so an
/// integer sample keeps every one of its steps and a floating point sample
/// keeps its fraction. Levels that are read in decibels or in loudness units
/// are converted when they are read, never stored twice.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioBuffer {
    sample_rate: u32,
    channels: usize,
    format: SampleFormat,
    samples: Vec<f64>,
}

impl AudioBuffer {
    /// An empty block of sound.
    pub fn new(sample_rate: u32, channels: usize, format: SampleFormat) -> R<AudioBuffer> {
        if channels == 0 {
            return Err("a block of sound needs at least one channel".to_string());
        }
        if sample_rate == 0 {
            return Err("a block of sound needs a sample rate above zero".to_string());
        }
        Ok(AudioBuffer {
            sample_rate,
            channels,
            format,
            samples: Vec::new(),
        })
    }

    /// A block of sound from floating point samples.
    pub fn from_f32(samples: &[f32], channels: usize, sample_rate: u32) -> R<AudioBuffer> {
        let buffer = AudioBuffer::new(sample_rate, channels, SampleFormat::Float32)?;
        if !samples.len().is_multiple_of(channels) {
            return Err(format!(
                "{} samples do not form whole frames of {channels} channels",
                samples.len()
            ));
        }
        Ok(AudioBuffer {
            samples: samples.iter().map(|&value| value as f64).collect(),
            ..buffer
        })
    }

    /// A block of sound from sixteen-bit samples.
    pub fn from_i16(samples: &[i16], channels: usize, sample_rate: u32) -> R<AudioBuffer> {
        let buffer = AudioBuffer::new(sample_rate, channels, SampleFormat::Int16)?;
        if !samples.len().is_multiple_of(channels) {
            return Err(format!(
                "{} samples do not form whole frames of {channels} channels",
                samples.len()
            ));
        }
        Ok(AudioBuffer {
            samples: samples.iter().map(|&value| value as f64).collect(),
            ..buffer
        })
    }

    /// A block of sound from twenty-four-bit samples.
    ///
    /// The samples are given as integers in the range the format covers.
    pub fn from_i24(samples: &[i32], channels: usize, sample_rate: u32) -> R<AudioBuffer> {
        let buffer = AudioBuffer::new(sample_rate, channels, SampleFormat::Int24)?;
        if !samples.len().is_multiple_of(channels) {
            return Err(format!(
                "{} samples do not form whole frames of {channels} channels",
                samples.len()
            ));
        }
        let limit = 8388608.0;
        for &value in samples {
            if (value as f64) < -limit || (value as f64) > limit - 1.0 {
                return Err(format!(
                    "the twenty-four-bit sample {value} is outside the range the format covers"
                ));
            }
        }
        Ok(AudioBuffer {
            samples: samples.iter().map(|&value| value as f64).collect(),
            ..buffer
        })
    }

    /// The rate the sound is sampled at, in hertz.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// How many channels the sound carries.
    pub fn channels(&self) -> usize {
        self.channels
    }

    /// The form the samples are stored in.
    pub fn format(&self) -> SampleFormat {
        self.format
    }

    /// The samples of the block, interleaved, in the domain of their format.
    pub fn samples(&self) -> &[f64] {
        &self.samples
    }

    /// How many frames the block holds.
    pub fn frames(&self) -> u64 {
        (self.samples.len() / self.channels) as u64
    }

    /// How long the block runs.
    pub fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.frames() as f64 / self.sample_rate as f64)
    }

    /// One sample of the block, in the domain of its format.
    pub fn sample(&self, frame: u64, channel: usize) -> R<f64> {
        if channel >= self.channels {
            return Err(format!(
                "the block carries {} channels, so there is no channel {channel}",
                self.channels
            ));
        }
        let index = frame as usize * self.channels + channel;
        if index >= self.samples.len() {
            return Err(format!(
                "the block holds {} frames, so there is no frame {frame}",
                self.frames()
            ));
        }
        Ok(self.samples[index])
    }

    /// One sample of the block, as a fraction of full scale.
    pub fn normalized_sample(&self, frame: u64, channel: usize) -> R<f64> {
        Ok(self.sample(frame, channel)? / self.format.full_scale_units())
    }

    /// The largest sample of a region, in the domain of the format.
    ///
    /// An empty region holds a peak of zero.
    pub fn peak(&self, region: Region) -> R<f64> {
        let (start, end) = self.region_bounds(region)?;
        let mut peak = 0.0f64;
        for &value in &self.samples[start..end] {
            let magnitude = value.abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
        Ok(peak)
    }

    /// The part of the block a region covers, as a block of its own.
    pub fn slice(&self, region: Region) -> R<AudioBuffer> {
        let (start, end) = self.region_bounds(region)?;
        Ok(AudioBuffer {
            sample_rate: self.sample_rate,
            channels: self.channels,
            format: self.format,
            samples: self.samples[start..end].to_vec(),
        })
    }

    /// The samples of the block as floating point, as a fraction of full scale.
    pub fn to_f32(&self) -> Vec<f32> {
        let scale = self.format.full_scale_units();
        self.samples
            .iter()
            .map(|&value| (value / scale) as f32)
            .collect()
    }

    /// The samples of the block as sixteen-bit integers.
    pub fn to_i16(&self) -> Vec<i16> {
        let scale = self.format.full_scale_units();
        self.samples
            .iter()
            .map(|&value| quantize(value / scale, 32768.0, 32767.0) as i16)
            .collect()
    }

    /// The samples of the block as twenty-four-bit integers.
    pub fn to_i24(&self) -> Vec<i32> {
        let scale = self.format.full_scale_units();
        self.samples
            .iter()
            .map(|&value| quantize(value / scale, 8388608.0, 8388607.0) as i32)
            .collect()
    }

    /// The samples of the block as little-endian bytes of its own format.
    pub fn to_pcm_bytes(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.samples.len() * self.format.bytes_per_sample());
        match self.format {
            SampleFormat::Float32 => {
                for &value in &self.samples {
                    out.extend_from_slice(&(value as f32).to_le_bytes());
                }
            }
            SampleFormat::Int16 => {
                for value in self.to_i16() {
                    out.extend_from_slice(&value.to_le_bytes());
                }
            }
            SampleFormat::Int24 => {
                for value in self.to_i24() {
                    out.extend_from_slice(&value.to_le_bytes()[0..3]);
                }
            }
        }
        out
    }

    /// The sample indexes a region covers inside the block.
    fn region_bounds(&self, region: Region) -> R<(usize, usize)> {
        if region.end > self.frames() {
            return Err(format!(
                "the region ends at frame {} but the block holds {} frames",
                region.end,
                self.frames()
            ));
        }
        Ok((
            region.start as usize * self.channels,
            region.end as usize * self.channels,
        ))
    }
}

/// Round a scaled sample to the nearest step of a signed integer format.
///
/// The value arrives as a fraction of full scale. The negative limit is the
/// magnitude of the smallest step of the format, so the scaling multiplies
/// by that magnitude and the bounds are the ends of the range the format
/// covers.
fn quantize(value: f64, negative_limit: f64, positive_limit: f64) -> i64 {
    let scaled = (value * negative_limit).round();
    if scaled < -negative_limit {
        -negative_limit as i64
    } else if scaled > positive_limit {
        positive_limit as i64
    } else {
        scaled as i64
    }
}

// ---------------------------------------------------------------------------
// The regions and the selection
// ---------------------------------------------------------------------------

/// A span of frames inside a block of sound, counted from its first frame.
///
/// The span holds the frames from `start` up to but not including `end`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Region {
    start: u64,
    end: u64,
}

impl Region {
    /// A span that runs from one frame up to another.
    pub fn new(start: u64, end: u64) -> R<Region> {
        if end < start {
            return Err(format!(
                "the region ends at frame {end} but starts at frame {start}"
            ));
        }
        Ok(Region { start, end })
    }

    /// The first frame of the region.
    pub fn start(&self) -> u64 {
        self.start
    }

    /// The frame the region ends before.
    pub fn end(&self) -> u64 {
        self.end
    }

    /// How many frames the region holds.
    pub fn len(&self) -> u64 {
        self.end - self.start
    }

    /// Whether the region holds no frames.
    pub fn is_empty(&self) -> bool {
        self.start == self.end
    }

    /// Whether a frame falls inside the region.
    pub fn contains(&self, frame: u64) -> bool {
        frame >= self.start && frame < self.end
    }
}

/// A region of one part of the program the editor has selected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Selection {
    segment: usize,
    region: Region,
}

impl Selection {
    /// The part of the program the selection sits in.
    pub fn segment(&self) -> usize {
        self.segment
    }

    /// The frames the selection covers.
    pub fn region(&self) -> Region {
        self.region
    }
}

// ---------------------------------------------------------------------------
// The fades
// ---------------------------------------------------------------------------

/// The shape a fade follows.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FadeCurve {
    /// The level rises or falls at a constant rate.
    Linear,
    /// The level rises or falls so the power stays even.
    EqualPower,
    /// The level rises or falls slowly at first and slowly at the end.
    SCurve,
    /// The level rises or falls at a rate that grows all the way.
    Exponential,
}

/// Which way a fade runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FadeDirection {
    /// The sound comes up from silence.
    In,
    /// The sound falls away to silence.
    Out,
}

impl FadeCurve {
    /// The gain a fade applies at a position along its length.
    ///
    /// The position runs from zero at the start of the fade to one at its
    /// end.
    pub fn gain(self, position: f64, direction: FadeDirection) -> f64 {
        let position = position.clamp(0.0, 1.0);
        match (self, direction) {
            (Self::Linear, FadeDirection::In) => position,
            (Self::Linear, FadeDirection::Out) => 1.0 - position,
            (Self::EqualPower, FadeDirection::In) => (std::f64::consts::FRAC_PI_2 * position).sin(),
            (Self::EqualPower, FadeDirection::Out) => {
                (std::f64::consts::FRAC_PI_2 * (1.0 - position)).sin()
            }
            (Self::SCurve, FadeDirection::In) => smooth_step(position),
            (Self::SCurve, FadeDirection::Out) => 1.0 - smooth_step(position),
            (Self::Exponential, FadeDirection::In) => exponential(position),
            (Self::Exponential, FadeDirection::Out) => exponential(1.0 - position),
        }
    }
}

/// The smooth curve that rises slowly at first and slowly at the end.
fn smooth_step(position: f64) -> f64 {
    position * position * (3.0 - 2.0 * position)
}

/// The curve that grows at a rate that increases all the way.
fn exponential(position: f64) -> f64 {
    const STEEPNESS: f64 = 5.0;
    let top = STEEPNESS.exp();
    ((STEEPNESS * position).exp() - 1.0) / (top - 1.0)
}

// ---------------------------------------------------------------------------
// The levels
// ---------------------------------------------------------------------------

/// What a measurement of a region found.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LoudnessReport {
    /// The gated integrated loudness, in loudness units.
    pub integrated_lufs: Option<f64>,
    /// The loudest four-tenths of a second, in loudness units.
    pub max_momentary_lufs: Option<f64>,
    /// The loudest three seconds, in loudness units.
    pub max_short_term_lufs: Option<f64>,
    /// The largest peak between two samples, in decibels full scale.
    pub true_peak_dbfs: f64,
    /// The largest sample, in decibels full scale.
    pub sample_peak_dbfs: f64,
    /// The average level, in decibels full scale.
    pub rms_dbfs: f64,
    /// How many frames the region holds.
    pub frames: u64,
    /// How long the region runs.
    pub seconds: f64,
}

/// Measure a region of a block of sound.
///
/// The loudness follows the published recommendation: the sound is weighted
/// by the filter the broadcast measurement uses, the result is split into
/// blocks of a tenth of a second and the integrated loudness is the average
/// of the blocks that pass the two gates.
pub fn measure_region(buffer: &AudioBuffer, region: Region) -> R<LoudnessReport> {
    if region.is_empty() {
        return Err("the region holds no frames to measure".to_string());
    }
    let (start, end) = buffer.region_bounds(region)?;
    let channels = buffer.channels();
    let scale = buffer.format.full_scale_units();
    let frames = region.len();

    let traces = map_indices(channels, |channel| {
        let values: Vec<f64> = buffer.samples[start..end]
            .iter()
            .skip(channel)
            .step_by(channels)
            .map(|&value| value / scale)
            .collect();
        measure_channel(&values, buffer.sample_rate)
    });

    let weights = channel_weights(channels);
    let blocks = traces
        .iter()
        .map(|trace| trace.blocks.len())
        .max()
        .unwrap_or(0);
    let mut combined = vec![0.0f64; blocks];
    for (trace, &weight) in traces.iter().zip(weights.iter()) {
        for (block, &mean_square) in trace.blocks.iter().enumerate() {
            if block < blocks {
                combined[block] += weight * mean_square;
            }
        }
    }

    let momentary = sliding_means(&combined, 4);
    let short_term = sliding_means(&combined, 30);
    let (integrated, _gated_blocks) = gated_loudness(&momentary);

    let sample_peak = traces.iter().map(|trace| trace.peak).fold(0.0f64, f64::max);
    let true_peak = traces
        .iter()
        .map(|trace| trace.true_peak)
        .fold(0.0f64, f64::max);
    let square_sum: f64 = traces.iter().map(|trace| trace.square_sum).sum();
    let rms = (square_sum / (frames as f64 * channels as f64)).sqrt();

    Ok(LoudnessReport {
        integrated_lufs: integrated,
        max_momentary_lufs: loudest(&momentary),
        max_short_term_lufs: loudest(&short_term),
        true_peak_dbfs: decibels(true_peak),
        sample_peak_dbfs: decibels(sample_peak),
        rms_dbfs: decibels(rms),
        frames,
        seconds: frames as f64 / buffer.sample_rate as f64,
    })
}

/// The loudest of a set of mean squares, in loudness units.
fn loudest(blocks: &[f64]) -> Option<f64> {
    blocks
        .iter()
        .map(|&mean_square| loudness_of(mean_square))
        .fold(None, |best, value| match best {
            Some(previous) if previous >= value => Some(previous),
            _ => Some(value),
        })
}

/// Measure a whole block of sound.
pub fn measure(buffer: &AudioBuffer) -> R<LoudnessReport> {
    let region = Region::new(0, buffer.frames())?;
    measure_region(buffer, region)
}

/// What one channel of a region holds.
struct ChannelTrace {
    /// The mean square of the weighted sound in every tenth of a second.
    blocks: Vec<f64>,
    /// The largest sample of the channel.
    peak: f64,
    /// The largest peak between two samples.
    true_peak: f64,
    /// The sum of the squares of the samples.
    square_sum: f64,
}

/// Measure one channel of a region.
fn measure_channel(values: &[f64], sample_rate: u32) -> ChannelTrace {
    let block_len = (sample_rate as usize / 10).max(1);
    let mut weighting = KWeighting::new(sample_rate);
    let mut blocks: Vec<f64> = Vec::new();
    let mut sum = 0.0f64;
    let mut count = 0usize;
    let mut peak = 0.0f64;
    let mut square_sum = 0.0f64;
    for &value in values {
        let magnitude = value.abs();
        if magnitude > peak {
            peak = magnitude;
        }
        square_sum += value * value;
        let weighted = weighting.process(value);
        sum += weighted * weighted;
        count += 1;
        if count == block_len {
            blocks.push(sum / count as f64);
            sum = 0.0;
            count = 0;
        }
    }
    if count > 0 {
        blocks.push(sum / count as f64);
    }
    ChannelTrace {
        blocks,
        peak,
        true_peak: true_peak_of(values),
        square_sum,
    }
}

/// The weight a channel carries in a loudness measurement.
fn channel_weights(channels: usize) -> Vec<f64> {
    match channels {
        1 => vec![1.0],
        2 => vec![1.0, 1.0],
        3 => vec![1.0, 1.0, 0.0],
        4 => vec![1.0, 1.0, 1.41, 1.41],
        6 => vec![1.0, 1.0, 1.0, 0.0, 1.41, 1.41],
        other => vec![1.0; other],
    }
}

/// The loudness a mean square reads, in loudness units.
fn loudness_of(mean_square: f64) -> f64 {
    -0.691 + 10.0 * mean_square.log10()
}

/// A level in decibels full scale.
fn decibels(amplitude: f64) -> f64 {
    if amplitude <= 0.0 {
        return -120.0;
    }
    20.0 * amplitude.log10()
}

/// The mean of every window of the given length, and of the whole run when
/// it is shorter than one window.
fn sliding_means(values: &[f64], window: usize) -> Vec<f64> {
    if values.is_empty() {
        return Vec::new();
    }
    if values.len() < window {
        let mean = values.iter().sum::<f64>() / values.len() as f64;
        return vec![mean];
    }
    let mut out = Vec::with_capacity(values.len() - window + 1);
    for start in 0..=(values.len() - window) {
        let mean = values[start..start + window].iter().sum::<f64>() / window as f64;
        out.push(mean);
    }
    out
}

/// The integrated loudness of the blocks that pass the two gates.
///
/// The absolute gate drops every block below the published floor. The
/// relative gate sits ten loudness units below the average of the blocks
/// that survived it, and every block below that is dropped as well. What
/// survives is averaged.
fn gated_loudness(blocks: &[f64]) -> (Option<f64>, usize) {
    const ABSOLUTE_GATE: f64 = -70.0;
    const RELATIVE_GATE_STEP: f64 = 10.0;
    let passing: Vec<f64> = blocks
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

/// The high shelf of the loudness weighting: the published corner, resonance
/// and gain of the recommendation.
const SHELF_CUTOFF: f64 = 1_681.974_450_955_532;
const SHELF_RESONANCE: f64 = 0.7071752369554193;
const SHELF_GAIN: f64 = 3.999843853973364;

/// The removal of the low frequencies of the loudness weighting: the
/// published corner and resonance.
const RUMBLE_CUTOFF: f64 = 38.13547087613982;
const RUMBLE_RESONANCE: f64 = 0.5003270373253953;

/// The published coefficients of the weighting filter at forty-eight
/// kilohertz, the rate the product's sound tracks carry. The derived
/// coefficients at any other rate are close to these but not exact, so the
/// published pair is held for the rate the product actually runs.
const PUBLISHED_SHELF: [f64; 5] = [
    1.53512485958697,
    -2.69169618940638,
    1.19839281085285,
    -1.69065929318241,
    0.73248077421585,
];
const PUBLISHED_RUMBLE: [f64; 5] = [1.0, -2.0, 1.0, -1.99004745483398, 0.99007225036621];

/// One two-pole section of a weighting filter, in direct form one.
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

/// The coefficients of the high shelf at one sample rate: the published
/// analog shelf, brought onto the digital frequency.
fn shelf_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (std::f64::consts::PI * SHELF_CUTOFF / sample_rate).tan();
    let level = 10f64.powf(SHELF_GAIN / 20.0);
    let root = level.sqrt();
    let share = tangent / SHELF_RESONANCE;
    let scale = 1.0 + share + tangent * tangent;
    [
        (level + root * share + tangent * tangent) / scale,
        (2.0 * (tangent * tangent - level)) / scale,
        (level - root * share + tangent * tangent) / scale,
        (2.0 * (tangent * tangent - 1.0)) / scale,
        (1.0 - share + tangent * tangent) / scale,
    ]
}

/// The coefficients of the low-frequency removal at one sample rate. The
/// published filter holds a double zero at zero frequency, so the numerator
/// is held and only the poles come from the transform.
fn rumble_coefficients(sample_rate: f64) -> [f64; 5] {
    let tangent = (std::f64::consts::PI * RUMBLE_CUTOFF / sample_rate).tan();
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

/// The weighting filter coefficients at one sample rate.
fn weighting_coefficients(sample_rate: u32) -> ([f64; 5], [f64; 5]) {
    if sample_rate == 48000 {
        (PUBLISHED_SHELF, PUBLISHED_RUMBLE)
    } else {
        let rate = sample_rate as f64;
        (shelf_coefficients(rate), rumble_coefficients(rate))
    }
}

/// The weighting filter: the high shelf followed by the removal of the low
/// frequencies.
struct KWeighting {
    shelf: TwoPole,
    rumble: TwoPole,
}

impl KWeighting {
    fn new(sample_rate: u32) -> Self {
        let (shelf, rumble) = weighting_coefficients(sample_rate);
        Self {
            shelf: TwoPole::new(shelf),
            rumble: TwoPole::new(rumble),
        }
    }

    fn process(&mut self, x: f64) -> f64 {
        self.rumble.process(self.shelf.process(x))
    }
}

/// The four-times oversampled peak kernel: a symmetric windowed
/// interpolation with a half-width of this many taps, a shaping of this
/// strength and a support radius slightly wider than the taps so the window
/// tapers away before it is cut.
const OVERSAMPLE_HALF: usize = 14;
const OVERSAMPLE_WIDTH: usize = 2 * OVERSAMPLE_HALF + 1;
const OVERSAMPLE_WINDOW: f64 = 10.0;
const OVERSAMPLE_RADIUS: f64 = 15.4;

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
/// four together cover every position a codec can put a peak. The kernel is
/// a sinc shaped by a window so the taps stay finite, and each phase is
/// scaled to sum to one so a steady signal reconstructs exactly.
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
                (std::f64::consts::PI * argument).sin() / (std::f64::consts::PI * argument)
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

/// The largest peak between the samples of one channel.
///
/// The reconstruction reads the samples around each position, so the first
/// and last few positions see a shortened kernel and read low. That is a
/// small edge of a long programme and never the loudest place.
fn true_peak_of(values: &[f64]) -> f64 {
    let phases = interpolation_phases();
    let count = values.len();
    let mut peak = 0.0f64;
    for position in 0..count {
        let mut here = 0.0f64;
        for phase in phases.iter() {
            let mut sum = 0.0;
            for (index, &tap) in phase.iter().enumerate() {
                let source = position as isize + index as isize - OVERSAMPLE_HALF as isize;
                if source >= 0 && (source as usize) < count {
                    sum += tap * values[source as usize];
                }
            }
            let magnitude = sum.abs();
            if magnitude > here {
                here = magnitude;
            }
        }
        if here > peak {
            peak = here;
        }
    }
    peak
}

// ---------------------------------------------------------------------------
// The silence
// ---------------------------------------------------------------------------

/// The settings a silence is trimmed with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SilenceSettings {
    /// The level below which a frame counts as silent, in decibels full scale.
    pub threshold_dbfs: f64,
    /// The shortest silent stretch that is worth removing, in milliseconds.
    pub minimum_silence_ms: f64,
    /// The silence kept at each end of a removed stretch, in milliseconds.
    pub keep_margin_ms: f64,
}

impl Default for SilenceSettings {
    fn default() -> Self {
        Self {
            threshold_dbfs: -60.0,
            minimum_silence_ms: 200.0,
            keep_margin_ms: 20.0,
        }
    }
}

/// The parts of a region that carry sound.
///
/// A frame carries sound when the loudest channel in it reaches the
/// threshold. The parts are returned in the order they sit in the region.
pub fn sound_regions(
    buffer: &AudioBuffer,
    region: Region,
    settings: &SilenceSettings,
) -> R<Vec<Region>> {
    let levels = frame_levels(buffer, region)?;
    let threshold = threshold_of(settings);
    let mut parts: Vec<Region> = Vec::new();
    let mut position = 0usize;
    while position < levels.len() {
        if levels[position] < threshold {
            position += 1;
            continue;
        }
        let start = position;
        while position < levels.len() && levels[position] >= threshold {
            position += 1;
        }
        parts.push(Region::new(
            region.start + start as u64,
            region.start + position as u64,
        )?);
    }
    Ok(parts)
}

/// The parts of a region that a silence trim keeps.
///
/// The sound is kept. A silence too short to be worth removing is kept as
/// well, because it is a breath between words and not a gap in the
/// programme. A silence worth removing keeps a margin at each of its ends,
/// so the sound around it does not start or stop abruptly.
pub fn kept_regions(
    buffer: &AudioBuffer,
    region: Region,
    settings: &SilenceSettings,
) -> R<Vec<Region>> {
    let levels = frame_levels(buffer, region)?;
    let threshold = threshold_of(settings);
    let minimum = frames_for(settings.minimum_silence_ms, buffer.sample_rate);
    let margin = frames_for(settings.keep_margin_ms, buffer.sample_rate) as usize;

    let mut parts: Vec<Region> = Vec::new();
    let mut position = 0usize;
    while position < levels.len() {
        let loud = levels[position] >= threshold;
        let start = position;
        while position < levels.len() && (levels[position] >= threshold) == loud {
            position += 1;
        }
        let end = position;
        if loud || ((end - start) as u64) < minimum {
            parts.push(Region::new(
                region.start + start as u64,
                region.start + end as u64,
            )?);
            continue;
        }
        // The silence is worth removing, so only the margins at its ends
        // stay.
        let head_end = start + margin;
        let tail_start = end.saturating_sub(margin);
        if head_end >= tail_start {
            // The two margins meet: the silence is kept whole.
            parts.push(Region::new(
                region.start + start as u64,
                region.start + end as u64,
            )?);
            continue;
        }
        if margin > 0 {
            parts.push(Region::new(
                region.start + start as u64,
                region.start + head_end as u64,
            )?);
            parts.push(Region::new(
                region.start + tail_start as u64,
                region.start + end as u64,
            )?);
        }
    }
    Ok(parts)
}

/// The level below which a frame counts as silent.
fn threshold_of(settings: &SilenceSettings) -> f64 {
    10f64.powf(settings.threshold_dbfs / 20.0)
}

/// The level of every frame of a region, as a fraction of full scale.
///
/// The level of a frame is the loudest sample in it and in the frames beside
/// it. A tone that crosses zero exactly on a sample of the grid therefore
/// reads as sound all the way through, instead of being broken into pieces
/// by a single quiet sample.
fn frame_levels(buffer: &AudioBuffer, region: Region) -> R<Vec<f64>> {
    let (start, _end) = buffer.region_bounds(region)?;
    let channels = buffer.channels();
    let scale = buffer.format.full_scale_units();
    let frames = region.len() as usize;
    let mut peaks = Vec::with_capacity(frames);
    for frame in 0..frames {
        let base = start + frame * channels;
        let mut loudest = 0.0f64;
        for channel in 0..channels {
            let magnitude = (buffer.samples[base + channel] / scale).abs();
            if magnitude > loudest {
                loudest = magnitude;
            }
        }
        peaks.push(loudest);
    }
    let mut levels = Vec::with_capacity(frames);
    for frame in 0..frames {
        let first = frame.saturating_sub(1);
        let last = (frame + 1).min(frames - 1);
        let mut loudest = 0.0f64;
        for peak in &peaks[first..=last] {
            if *peak > loudest {
                loudest = *peak;
            }
        }
        levels.push(loudest);
    }
    Ok(levels)
}

/// How many frames a span of milliseconds holds at a sample rate.
fn frames_for(milliseconds: f64, sample_rate: u32) -> u64 {
    if milliseconds <= 0.0 {
        return 0;
    }
    (milliseconds * sample_rate as f64 / 1000.0).round() as u64
}

// ---------------------------------------------------------------------------
// The editor
// ---------------------------------------------------------------------------

/// The state of the program the editor holds.
#[derive(Clone, Debug, PartialEq)]
struct EditorState {
    segments: Vec<AudioBuffer>,
    selection: Option<Selection>,
}

/// The stack of states the editor undoes and redoes.
#[derive(Clone, Debug, PartialEq)]
struct EditHistory {
    states: Vec<EditorState>,
    cursor: usize,
}

impl EditHistory {
    fn new(state: EditorState) -> EditHistory {
        EditHistory {
            states: vec![state],
            cursor: 0,
        }
    }

    fn push(&mut self, state: EditorState) {
        self.states.truncate(self.cursor + 1);
        self.states.push(state);
        self.cursor = self.states.len() - 1;
    }
}

/// A waveform editor over one block of sound.
///
/// The editor never writes over the material it was given. The source stays
/// exactly as it was handed over, every edit produces a new block, and the
/// history holds the states the edits produced so a change can be taken
/// back.
#[derive(Clone, Debug, PartialEq)]
pub struct WaveformEditor {
    source: AudioBuffer,
    history: EditHistory,
}

impl WaveformEditor {
    /// An editor over a block of sound.
    pub fn new(buffer: AudioBuffer) -> R<WaveformEditor> {
        if buffer.channels() == 0 {
            return Err("the material has no channels to edit".to_string());
        }
        if buffer.frames() == 0 {
            return Err("the material holds no frames to edit".to_string());
        }
        let state = EditorState {
            segments: vec![buffer.clone()],
            selection: None,
        };
        Ok(WaveformEditor {
            source: buffer,
            history: EditHistory::new(state),
        })
    }

    /// The material the editor started with, untouched.
    pub fn source(&self) -> &AudioBuffer {
        &self.source
    }

    /// The parts the program is made of.
    pub fn segments(&self) -> &[AudioBuffer] {
        &self.current().segments
    }

    /// How many parts the program is made of.
    pub fn segment_count(&self) -> usize {
        self.current().segments.len()
    }

    /// One part of the program.
    pub fn segment(&self, index: usize) -> R<&AudioBuffer> {
        self.current()
            .segments
            .get(index)
            .ok_or_else(|| format!("the program holds no part {index}"))
    }

    /// The region the editor has selected.
    pub fn selection(&self) -> Option<Selection> {
        self.current().selection
    }

    /// The whole program as one block of sound.
    pub fn program(&self) -> R<AudioBuffer> {
        let segments = &self.current().segments;
        let first = segments
            .first()
            .ok_or_else(|| "the program holds no parts".to_string())?;
        let mut joined = first.clone();
        joined.samples.clear();
        for segment in segments {
            if segment.channels() != joined.channels()
                || segment.format() != joined.format()
                || segment.sample_rate() != joined.sample_rate()
            {
                return Err("the parts of the program do not share a format".to_string());
            }
            joined.samples.extend_from_slice(segment.samples());
        }
        Ok(joined)
    }

    /// Select a region of one part of the program.
    pub fn select(&mut self, segment: usize, region: Region) -> R<()> {
        let buffer = self.segment(segment)?.clone();
        buffer.region_bounds(region)?;
        self.commit(|state| {
            state.selection = Some(Selection { segment, region });
            Ok(())
        })
    }

    /// Select the whole of one part of the program.
    pub fn select_all(&mut self, segment: usize) -> R<()> {
        let buffer = self.segment(segment)?.clone();
        let region = Region::new(0, buffer.frames())?;
        self.select(segment, region)
    }

    /// Take the selection away.
    pub fn clear_selection(&mut self) {
        let _ = self.commit(|state| {
            state.selection = None;
            Ok(())
        });
    }

    /// Keep only the frames a region covers, and drop the rest.
    pub fn trim(&mut self, segment: usize, region: Region) -> R<()> {
        let buffer = self.segment(segment)?.clone();
        let trimmed = buffer.slice(region)?;
        self.commit(|state| {
            state.segments[segment] = trimmed;
            state.selection = None;
            Ok(())
        })
    }

    /// Cut a part of the program in two at a frame.
    pub fn split(&mut self, segment: usize, frame: u64) -> R<()> {
        let buffer = self.segment(segment)?.clone();
        let frames = buffer.frames();
        if frame == 0 || frame >= frames {
            return Err(format!(
                "a part is cut at a frame inside it, and this one holds {frames} frames"
            ));
        }
        let head = buffer.slice(Region::new(0, frame)?)?;
        let tail = buffer.slice(Region::new(frame, frames)?)?;
        self.commit(|state| {
            state.segments.remove(segment);
            state.segments.insert(segment, head);
            state.segments.insert(segment + 1, tail);
            state.selection = None;
            Ok(())
        })
    }

    /// Put parts of the program together into one.
    ///
    /// The parts are joined in the order they are given, and the joined part
    /// takes the place of the earliest of them.
    pub fn join(&mut self, segments: &[usize]) -> R<()> {
        if segments.len() < 2 {
            return Ok(());
        }
        let mut ordered = segments.to_vec();
        ordered.sort_unstable();
        for pair in ordered.windows(2) {
            if pair[0] == pair[1] {
                return Err(format!("the part {} is joined to itself", pair[0]));
            }
        }
        let mut buffers = Vec::with_capacity(segments.len());
        for &index in segments {
            buffers.push(self.segment(index)?.clone());
        }
        let first = &buffers[0];
        for buffer in &buffers[1..] {
            if buffer.channels() != first.channels()
                || buffer.format() != first.format()
                || buffer.sample_rate() != first.sample_rate()
            {
                return Err("the parts of the program do not share a format".to_string());
            }
        }
        let mut joined = first.clone();
        joined.samples.clear();
        for buffer in &buffers {
            joined.samples.extend_from_slice(buffer.samples());
        }
        let anchor = ordered[0];
        self.commit(|state| {
            let mut rebuilt: Vec<AudioBuffer> = Vec::with_capacity(state.segments.len());
            for (index, buffer) in state.segments.iter().enumerate() {
                if index == anchor {
                    rebuilt.push(joined.clone());
                }
                if !segments.contains(&index) {
                    rebuilt.push(buffer.clone());
                }
            }
            state.segments = rebuilt;
            state.selection = None;
            Ok(())
        })
    }

    /// The frames the selection covers, as a block of sound.
    pub fn extract_selection(&self) -> R<AudioBuffer> {
        let selection = self
            .selection()
            .ok_or_else(|| "nothing is selected".to_string())?;
        let buffer = self.segment(selection.segment)?;
        buffer.slice(selection.region())
    }

    /// Take the selected frames away.
    pub fn remove_selection(&mut self) -> R<()> {
        let selection = self
            .selection()
            .ok_or_else(|| "nothing is selected".to_string())?;
        let segment = selection.segment;
        let region = selection.region();
        let buffer = self.segment(segment)?.clone();
        let mut kept = buffer.slice(Region::new(0, region.start())?)?;
        kept.samples
            .extend_from_slice(&buffer.samples[(region.end() as usize * buffer.channels())..]);
        self.commit(|state| {
            state.segments[segment] = kept;
            state.selection = None;
            Ok(())
        })
    }

    /// Put a block of sound into a part of the program at a frame.
    pub fn insert_at(&mut self, segment: usize, frame: u64, block: &AudioBuffer) -> R<()> {
        let buffer = self.segment(segment)?.clone();
        if frame > buffer.frames() {
            return Err(format!(
                "the part holds {} frames, so there is no frame {frame} to put sound at",
                buffer.frames()
            ));
        }
        if block.channels() != buffer.channels()
            || block.format() != buffer.format()
            || block.sample_rate() != buffer.sample_rate()
        {
            return Err("the sound put in does not share the format of the part".to_string());
        }
        let mut samples = Vec::with_capacity(buffer.samples().len() + block.samples().len());
        let at = frame as usize * buffer.channels();
        samples.extend_from_slice(&buffer.samples[..at]);
        samples.extend_from_slice(block.samples());
        samples.extend_from_slice(&buffer.samples[at..]);
        self.commit(|state| {
            let mut buffer = state.segments[segment].clone();
            buffer.samples = samples;
            state.segments[segment] = buffer;
            state.selection = None;
            Ok(())
        })
    }

    /// Put a block of sound where the selection sits, replacing it.
    ///
    /// With nothing selected the sound goes onto the end of the last part.
    pub fn paste(&mut self, block: &AudioBuffer) -> R<()> {
        match self.selection() {
            Some(selection) => {
                let segment = selection.segment;
                let region = selection.region();
                let buffer = self.segment(segment)?.clone();
                let (start, end) = buffer.region_bounds(region)?;
                if block.channels() != buffer.channels()
                    || block.format() != buffer.format()
                    || block.sample_rate() != buffer.sample_rate()
                {
                    return Err(
                        "the sound put in does not share the format of the part".to_string()
                    );
                }
                let mut kept = buffer.clone();
                kept.samples.truncate(start);
                kept.samples.extend_from_slice(block.samples());
                kept.samples.extend_from_slice(&buffer.samples[end..]);
                self.commit(|state| {
                    state.segments[segment] = kept;
                    state.selection = None;
                    Ok(())
                })
            }
            None => {
                let segment = self.segment_count().saturating_sub(1);
                let frames = self.segment(segment)?.frames();
                self.insert_at(segment, frames, block)
            }
        }
    }

    /// Bring the sound up from silence over a region.
    pub fn fade_in(
        &mut self,
        segment: usize,
        region: Region,
        duration_ms: f64,
        curve: FadeCurve,
    ) -> R<()> {
        self.fade(segment, region, duration_ms, curve, FadeDirection::In)
    }

    /// Take the sound down to silence over a region.
    pub fn fade_out(
        &mut self,
        segment: usize,
        region: Region,
        duration_ms: f64,
        curve: FadeCurve,
    ) -> R<()> {
        self.fade(segment, region, duration_ms, curve, FadeDirection::Out)
    }

    /// The gain the sound of a region is changed by.
    pub fn apply_gain(&mut self, segment: usize, region: Region, decibels: f64) -> R<()> {
        self.segment(segment)?.region_bounds(region)?;
        if !decibels.is_finite() {
            return Err("the gain must be finite".to_string());
        }
        let gain = 10f64.powf(decibels / 20.0);
        if !gain.is_finite() {
            return Err("the gain exceeds the supported range".to_string());
        }
        self.commit(|state| {
            let buffer = &mut state.segments[segment];
            apply_gain_to_region(buffer, region, gain);
            Ok(())
        })
    }

    /// Take the direct-current offset out of the sound of a region.
    pub fn remove_dc_offset(&mut self, segment: usize, region: Region) -> R<()> {
        self.segment(segment)?.region_bounds(region)?;
        self.commit(|state| {
            let buffer = &mut state.segments[segment];
            remove_offset_from_region(buffer, region);
            Ok(())
        })
    }

    /// Bring the loudest sample of a region to a level.
    pub fn normalize_peak(&mut self, segment: usize, region: Region, target_dbfs: f64) -> R<()> {
        let target = 10f64.powf(target_dbfs / 20.0);
        let buffer = self.segment(segment)?.clone();
        let (start, end) = buffer.region_bounds(region)?;
        let scale = buffer.format.full_scale_units();
        let mut peak = 0.0f64;
        for &value in &buffer.samples[start..end] {
            let magnitude = (value / scale).abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
        if peak <= 0.0 {
            return Err("the region holds no sound to bring up".to_string());
        }
        self.apply_gain(segment, region, decibels_of(target / peak))
    }

    /// Bring the loudest peak between the samples of a region to a level.
    pub fn normalize_true_peak(
        &mut self,
        segment: usize,
        region: Region,
        target_dbfs: f64,
    ) -> R<()> {
        let report = measure_region(&self.segment(segment)?.clone(), region)?;
        let true_peak = 10f64.powf(report.true_peak_dbfs / 20.0);
        if true_peak <= 0.0 {
            return Err("the region holds no sound to bring up".to_string());
        }
        let target = 10f64.powf(target_dbfs / 20.0);
        self.apply_gain(segment, region, decibels_of(target / true_peak))
    }

    /// Bring the loudness of a region to a level.
    pub fn normalize_loudness(
        &mut self,
        segment: usize,
        region: Region,
        target_lufs: f64,
    ) -> R<()> {
        let report = measure_region(&self.segment(segment)?.clone(), region)?;
        let integrated = report
            .integrated_lufs
            .ok_or_else(|| "the region holds no sound loud enough to measure".to_string())?;
        self.apply_gain(segment, region, target_lufs - integrated)
    }

    /// Bring the average level of a region to a level.
    pub fn normalize_rms(&mut self, segment: usize, region: Region, target_dbfs: f64) -> R<()> {
        let report = measure_region(&self.segment(segment)?.clone(), region)?;
        let rms = 10f64.powf(report.rms_dbfs / 20.0);
        if rms <= 0.0 {
            return Err("the region holds no sound to bring up".to_string());
        }
        let target = 10f64.powf(target_dbfs / 20.0);
        self.apply_gain(segment, region, decibels_of(target / rms))
    }

    /// Take the silence out of a part of the program.
    pub fn trim_silence(&mut self, segment: usize, settings: &SilenceSettings) -> R<()> {
        let buffer = self.segment(segment)?.clone();
        let region = Region::new(0, buffer.frames())?;
        let kept = kept_regions(&buffer, region, settings)?;
        let mut samples: Vec<f64> = Vec::new();
        for part in kept {
            let piece = buffer.slice(part)?;
            samples.extend_from_slice(piece.samples());
        }
        self.commit(|state| {
            let mut buffer = state.segments[segment].clone();
            buffer.samples = samples;
            state.segments[segment] = buffer;
            state.selection = None;
            Ok(())
        })
    }

    /// Take the last edit back.
    ///
    /// The answer says whether there was an edit to take back.
    pub fn undo(&mut self) -> bool {
        if self.history.cursor == 0 {
            return false;
        }
        self.history.cursor -= 1;
        true
    }

    /// Put the last edit back.
    ///
    /// The answer says whether there was an edit to put back.
    pub fn redo(&mut self) -> bool {
        if self.history.cursor + 1 >= self.history.states.len() {
            return false;
        }
        self.history.cursor += 1;
        true
    }

    /// Whether an edit can be taken back.
    pub fn can_undo(&self) -> bool {
        self.history.cursor > 0
    }

    /// Whether an edit can be put back.
    pub fn can_redo(&self) -> bool {
        self.history.cursor + 1 < self.history.states.len()
    }

    /// How many states the history holds.
    pub fn history_depth(&self) -> usize {
        self.history.states.len()
    }

    /// The state the program is in.
    fn current(&self) -> &EditorState {
        &self.history.states[self.history.cursor]
    }

    /// Change the program and put the change on the history.
    fn commit<F>(&mut self, change: F) -> R<()>
    where
        F: FnOnce(&mut EditorState) -> R<()>,
    {
        let mut next = self.current().clone();
        change(&mut next)?;
        self.history.push(next);
        Ok(())
    }

    /// Apply a fade over a region.
    fn fade(
        &mut self,
        segment: usize,
        region: Region,
        duration_ms: f64,
        curve: FadeCurve,
        direction: FadeDirection,
    ) -> R<()> {
        if duration_ms <= 0.0 {
            return Err("a fade needs a length above zero".to_string());
        }
        let buffer = self.segment(segment)?.clone();
        buffer.region_bounds(region)?;
        let span = region.len();
        if span == 0 {
            return Err("the region holds no frames to fade".to_string());
        }
        let frames = frames_for(duration_ms, buffer.sample_rate).min(span);
        self.commit(|state| {
            let buffer = &mut state.segments[segment];
            apply_fade_to_region(buffer, region, curve, direction, frames);
            Ok(())
        })
    }
}

/// Change the level of the sound of a region.
fn apply_gain_to_region(buffer: &mut AudioBuffer, region: Region, gain: f64) {
    let (start, end) = match buffer.region_bounds(region) {
        Ok(bounds) => bounds,
        Err(_) => return,
    };
    for value in &mut buffer.samples[start..end] {
        *value *= gain;
    }
}

/// Take the direct-current offset out of the sound of a region.
///
/// The offset of each channel is the average of the channel over the region,
/// and the average of the whole region is taken out of every frame of it.
fn remove_offset_from_region(buffer: &mut AudioBuffer, region: Region) {
    let channels = buffer.channels();
    let (start, end) = match buffer.region_bounds(region) {
        Ok(bounds) => bounds,
        Err(_) => return,
    };
    if start >= end {
        return;
    }
    let frames = (end - start) / channels;
    if frames == 0 {
        return;
    }
    let mut offsets = vec![0.0f64; channels];
    for frame in 0..frames {
        let base = start + frame * channels;
        for (channel, offset) in offsets.iter_mut().enumerate() {
            *offset += buffer.samples[base + channel];
        }
    }
    for offset in offsets.iter_mut() {
        *offset /= frames as f64;
    }
    for frame in 0..frames {
        let base = start + frame * channels;
        for (channel, &offset) in offsets.iter().enumerate() {
            buffer.samples[base + channel] -= offset;
        }
    }
}

/// Apply a fade over a region.
///
/// The fade covers the start of the region when the sound comes up and the
/// end of it when the sound goes down. The first frame of a fade that comes
/// up is silent and the last frame of a fade that goes down is silent, so
/// the ends of the region are always reached exactly.
fn apply_fade_to_region(
    buffer: &mut AudioBuffer,
    region: Region,
    curve: FadeCurve,
    direction: FadeDirection,
    frames: u64,
) {
    let channels = buffer.channels();
    if buffer.region_bounds(region).is_err() {
        return;
    }
    let span = region.len();
    if span == 0 || frames == 0 {
        return;
    }
    let fade_start = match direction {
        FadeDirection::In => region.start(),
        FadeDirection::Out => region.end() - frames,
    };
    let faded: Vec<Vec<f64>> = map_indices(channels, |channel| {
        let values = channel_of(buffer, channel);
        let mut out = values.clone();
        for step in 0..frames as usize {
            let position = if frames == 1 {
                match direction {
                    FadeDirection::In => 0.0,
                    FadeDirection::Out => 1.0,
                }
            } else {
                step as f64 / (frames - 1) as f64
            };
            let gain = curve.gain(position, direction);
            let frame = fade_start as usize + step;
            if frame < out.len() {
                out[frame] *= gain;
            }
        }
        out
    });
    for (channel, values) in faded.iter().enumerate() {
        for (frame, &value) in values.iter().enumerate() {
            buffer.samples[frame * channels + channel] = value;
        }
    }
}

/// The samples of one channel of a block, in order.
fn channel_of(buffer: &AudioBuffer, channel: usize) -> Vec<f64> {
    let channels = buffer.channels();
    buffer
        .samples()
        .iter()
        .skip(channel)
        .step_by(channels)
        .copied()
        .collect()
}

/// A level in decibels from a ratio of two levels.
fn decibels_of(ratio: f64) -> f64 {
    if ratio <= 0.0 {
        return -120.0;
    }
    20.0 * ratio.log10()
}

/// Run the work over every index at the same time and hand the results back
/// in order.
///
/// The work is split across the cores the machine has and the results are
/// put back in the order of the indices, so the answer does not depend on
/// how many cores the machine has.
fn map_indices<T, F>(count: usize, work: F) -> Vec<T>
where
    F: Fn(usize) -> T + Sync,
    T: Send,
{
    if count == 0 {
        return Vec::new();
    }
    let workers = worker_count(count);
    if workers <= 1 {
        return (0..count).map(work).collect();
    }
    let indices: Vec<usize> = (0..count).collect();
    let chunk = count.div_ceil(workers);
    let mut parts: Vec<Vec<T>> = Vec::new();
    std::thread::scope(|scope| {
        let mut handles = Vec::new();
        for part in indices.chunks(chunk) {
            let work = &work;
            handles.push(
                scope.spawn(move || part.iter().map(|&index| work(index)).collect::<Vec<T>>()),
            );
        }
        for handle in handles {
            parts.push(handle.join().expect("a worker thread finishes its share"));
        }
    });
    parts.into_iter().flatten().collect()
}

/// How many threads a piece of work is split across.
fn worker_count(count: usize) -> usize {
    let cores = std::thread::available_parallelism()
        .map(|value| value.get())
        .unwrap_or(1);
    cores.min(count).max(1)
}

// ---------------------------------------------------------------------------
// The ringtone
// ---------------------------------------------------------------------------

/// The settings a ringtone is cut with.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingtoneSettings {
    /// How long the ringtone runs.
    ///
    /// Thirty seconds by default, and the caller may ask for as long as the
    /// source holds.
    pub target_duration: Duration,
    /// Where the cut starts in the source.
    ///
    /// The beginning of the source when the caller does not choose.
    pub start: Option<Duration>,
}

impl Default for RingtoneSettings {
    fn default() -> Self {
        Self {
            target_duration: Duration::from_secs(30),
            start: None,
        }
    }
}

/// The window of a soundtrack a ringtone is cut from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RingtoneWindow {
    /// Where the window starts in the source.
    pub start: Duration,
    /// How long the window runs.
    pub duration: Duration,
    /// The first frame of the window in the source.
    pub start_frame: u64,
    /// How many frames the window holds.
    pub frames: u64,
}

/// Choose the window of a soundtrack that makes the best ringtone.
///
/// The window of the requested length with the highest average level is
/// chosen, and the earliest of several such windows wins, so the answer
/// depends on nothing outside the material.
pub fn choose_ringtone_window(
    buffer: &AudioBuffer,
    settings: &RingtoneSettings,
) -> R<RingtoneWindow> {
    let frames = buffer.frames();
    if frames == 0 {
        return Err("the soundtrack holds no frames to cut".to_string());
    }
    let window_frames = frames_for(
        settings.target_duration.as_secs_f64() * 1000.0,
        buffer.sample_rate(),
    );
    if window_frames == 0 {
        return Err("the target length is shorter than one frame".to_string());
    }
    let rate = buffer.sample_rate() as f64;
    if let Some(start) = settings.start {
        // The caller chose where the cut starts, so the window starts there
        // and no search is made.
        let start_frame = (start.as_secs_f64() * rate).round() as u64;
        if start_frame >= frames {
            return Err(format!(
                "the cut starts at {start:?} but the soundtrack holds only {} frames",
                frames
            ));
        }
        let held = window_frames.min(frames - start_frame);
        return Ok(RingtoneWindow {
            start: Duration::from_secs_f64(start_frame as f64 / rate),
            duration: Duration::from_secs_f64(held as f64 / rate),
            start_frame,
            frames: held,
        });
    }
    if window_frames >= frames {
        return Ok(RingtoneWindow {
            start: Duration::ZERO,
            duration: buffer.duration(),
            start_frame: 0,
            frames,
        });
    }

    let channels = buffer.channels();
    let scale = buffer.format.full_scale_units();
    let energy: Vec<f64> = (0..frames as usize)
        .map(|frame| {
            let base = frame * channels;
            let mut sum = 0.0;
            for channel in 0..channels {
                let value = buffer.samples[base + channel] / scale;
                sum += value * value;
            }
            sum
        })
        .collect();

    let mut window_sum: f64 = energy[..window_frames as usize].iter().sum();
    let mut best = window_sum;
    let mut best_start = 0u64;
    for start in 1..=(frames - window_frames) {
        window_sum -= energy[(start - 1) as usize];
        window_sum += energy[(start + window_frames - 1) as usize];
        if window_sum > best {
            best = window_sum;
            best_start = start;
        }
    }

    Ok(RingtoneWindow {
        start: Duration::from_secs_f64(best_start as f64 / buffer.sample_rate() as f64),
        duration: Duration::from_secs_f64(window_frames as f64 / buffer.sample_rate() as f64),
        start_frame: best_start,
        frames: window_frames,
    })
}

/// The version of the MPEG audio a frame belongs to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mp3Version {
    /// The first version of the standard.
    Mpeg1,
    /// The second version of the standard.
    Mpeg2,
    /// The half-rate version of the second version of the standard.
    Mpeg25,
}

/// One frame of an MPEG audio stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Mp3Frame {
    /// Where the frame starts in the source.
    pub offset: usize,
    /// How many bytes the frame holds.
    pub length: usize,
    /// The rate the frame carries, in bits per second.
    pub bitrate_bps: u32,
    /// The rate the frame is sampled at, in hertz.
    pub sample_rate: u32,
    /// How many channels the frame carries.
    pub channels: usize,
    /// How many samples of sound the frame holds, per channel.
    pub samples: u32,
    /// The version of the standard the frame belongs to.
    pub version: Mp3Version,
    /// The layer of the frame.
    pub layer: u8,
    /// Whether the frame carries padding.
    pub padding: bool,
}

impl Mp3Frame {
    /// How long the frame runs.
    pub fn duration(&self) -> Duration {
        Duration::from_secs_f64(self.samples as f64 / self.sample_rate as f64)
    }
}

/// The bit rates the standard allows, in kilobits per second.
///
/// The first table is the first version of the standard, the second the
/// second version and the half-rate version.
const BITRATE_MPEG1: [u32; 15] = [
    0, 32, 40, 48, 56, 64, 80, 96, 112, 128, 160, 192, 224, 256, 320,
];
const BITRATE_MPEG2: [u32; 15] = [0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160];

/// The sample rates the standard allows, in hertz.
const SAMPLE_RATES: [[u32; 3]; 3] = [
    [44100, 48000, 32000],
    [22050, 24000, 16000],
    [11025, 12000, 8000],
];

/// Read the header of one frame.
///
/// The header is four bytes at the start of the frame, and it carries the
/// rate, the sample rate and the length of the frame.
pub fn parse_mp3_frame(bytes: &[u8], offset: usize) -> R<Mp3Frame> {
    if offset + 4 > bytes.len() {
        return Err("the frame header is not there".to_string());
    }
    let header = u32::from_be_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ]);
    if header & 0xFFE0_0000 != 0xFFE0_0000 {
        return Err("the frame does not start with a frame header".to_string());
    }
    let version = match (header >> 19) & 0x3 {
        0b00 => Mp3Version::Mpeg25,
        0b10 => Mp3Version::Mpeg2,
        0b11 => Mp3Version::Mpeg1,
        _ => return Err("the frame names a reserved version".to_string()),
    };
    let layer = match (header >> 17) & 0x3 {
        0b01 => 3u8,
        0b10 => 2u8,
        0b11 => 1u8,
        _ => return Err("the frame names a reserved layer".to_string()),
    };
    let bitrate_index = ((header >> 12) & 0xF) as usize;
    let rate_index = ((header >> 10) & 0x3) as usize;
    let padding = (header >> 9) & 0x1 == 1;
    let channel_mode = (header >> 6) & 0x3;

    let table = match version {
        Mp3Version::Mpeg1 => &BITRATE_MPEG1,
        _ => &BITRATE_MPEG2,
    };
    if bitrate_index == 0 {
        return Err("the frame names a free rate that cannot be measured".to_string());
    }
    if bitrate_index == 15 {
        return Err("the frame names a reserved rate".to_string());
    }
    let bitrate_bps = table[bitrate_index] * 1000;
    let rate_row = match version {
        Mp3Version::Mpeg1 => 0,
        Mp3Version::Mpeg2 => 1,
        Mp3Version::Mpeg25 => 2,
    };
    let sample_rate = SAMPLE_RATES[rate_row][rate_index];
    if sample_rate == 0 {
        return Err("the frame names a reserved sample rate".to_string());
    }
    let channels = if channel_mode == 3 { 1 } else { 2 };
    let samples = match (layer, version) {
        (1, _) => 384u32,
        (2, Mp3Version::Mpeg1) => 1152,
        (2, _) => return Err("the second layer is not defined for this version".to_string()),
        (3, Mp3Version::Mpeg1) => 1152,
        (3, _) => 576,
        _ => return Err("the frame names a reserved layer".to_string()),
    };

    let length = match layer {
        1 => (12 * bitrate_bps / sample_rate) as usize * 4 + usize::from(padding),
        2 | 3 => {
            let samples_per_frame = if version == Mp3Version::Mpeg1 {
                144
            } else {
                72
            };
            (samples_per_frame * bitrate_bps / sample_rate) as usize + usize::from(padding)
        }
        _ => return Err("the frame names a reserved layer".to_string()),
    };
    if length == 0 {
        return Err("the frame holds no bytes".to_string());
    }
    let protection = (header >> 16) & 0x1 == 0;
    let overhead = if protection { 2 } else { 0 };

    Ok(Mp3Frame {
        offset,
        length: length + overhead,
        bitrate_bps,
        sample_rate,
        channels,
        samples,
        version,
        layer,
        padding,
    })
}

/// Every frame of an MPEG audio source.
///
/// The scan starts at the first frame header it finds, so a source that
/// carries a tag before its sound is read from the sound onwards.
pub fn walk_mp3_frames(bytes: &[u8]) -> R<Vec<Mp3Frame>> {
    let mut frames = Vec::new();
    let mut offset = 0usize;
    while offset + 4 <= bytes.len() {
        let candidate = u32::from_be_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ]);
        if candidate & 0xFFE0_0000 == 0xFFE0_0000 {
            if let Ok(frame) = parse_mp3_frame(bytes, offset) {
                if offset + frame.length > bytes.len() {
                    break;
                }
                frames.push(frame);
                offset += frame.length;
                continue;
            }
        }
        offset += 1;
    }
    if frames.is_empty() {
        return Err("the source holds no frames".to_string());
    }
    Ok(frames)
}

/// A cut taken out of an MPEG audio source.
#[derive(Clone, Debug, PartialEq)]
pub struct Mp3Cut {
    /// The bytes of the frames the cut holds.
    pub bytes: Vec<u8>,
    /// Where the cut starts in the source.
    pub start: Duration,
    /// How long the cut runs.
    pub duration: Duration,
    /// How many frames the cut holds.
    pub frames: usize,
}

/// Cut the frames of an MPEG audio source that cover a span of time.
///
/// The span is covered by whole frames: a frame that begins before the span
/// and ends inside it is taken whole, because a frame cannot be cut in half
/// without breaking the decoder that reads it.
pub fn slice_mp3_frames(bytes: &[u8], start: Duration, end: Duration) -> R<Mp3Cut> {
    if end < start {
        return Err(format!("the span ends at {end:?} but starts at {start:?}"));
    }
    let frames = walk_mp3_frames(bytes)?;
    let mut taken: Vec<Mp3Frame> = Vec::new();
    let mut position = Duration::ZERO;
    for frame in &frames {
        let length = frame.duration();
        let frame_end = position + length;
        if frame_end > start && position < end {
            taken.push(*frame);
        }
        position = frame_end;
        if position >= end {
            break;
        }
    }
    if taken.is_empty() {
        return Err("the span holds no frames of the source".to_string());
    }
    let first = taken[0];
    let last = taken[taken.len() - 1];
    let bytes = bytes[first.offset..(last.offset + last.length)].to_vec();
    let duration: Duration = taken.iter().map(|frame| frame.duration()).sum();
    Ok(Mp3Cut {
        bytes,
        start: position_before(&frames, first.offset),
        duration,
        frames: taken.len(),
    })
}

/// Where a frame sits in the time of a source.
fn position_before(frames: &[Mp3Frame], offset: usize) -> Duration {
    let mut position = Duration::ZERO;
    for frame in frames {
        if frame.offset == offset {
            return position;
        }
        position += frame.duration();
    }
    position
}

/// Cut a ringtone out of an MPEG audio source.
///
/// The cut starts where the settings ask and runs for the target length,
/// whole frames at a time.
pub fn cut_ringtone(bytes: &[u8], settings: &RingtoneSettings) -> R<Mp3Cut> {
    let start = settings.start.unwrap_or(Duration::ZERO);
    let end = start + settings.target_duration;
    slice_mp3_frames(bytes, start, end)
}

/// The configuration that describes an AAC track.
#[derive(Clone, Debug, PartialEq)]
pub struct AacConfig {
    /// The rate the sound is sampled at, in hertz.
    pub sample_rate: u32,
    /// How many channels the sound carries.
    pub channels: usize,
    /// The configuration that describes the frames, in the form the standard
    /// gives it.
    pub audio_specific_config: Vec<u8>,
}

impl AacConfig {
    /// The configuration of a track of low-complexity AAC.
    pub fn low_complexity(sample_rate: u32, channels: usize) -> R<AacConfig> {
        const RATES: [u32; 13] = [
            96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000, 7350,
        ];
        let index = RATES
            .iter()
            .position(|&rate| rate == sample_rate)
            .ok_or_else(|| {
                format!("the sample rate {sample_rate} is not one the standard names")
            })?;
        if channels == 0 || channels > 8 || channels == 7 {
            return Err(format!(
                "a track of {channels} channels cannot be described"
            ));
        }
        // The object type of low-complexity AAC, the index of the sample
        // rate, the number of channels and the three flags that follow.
        // Channel configuration seven means eight channels in the AAC
        // configuration. Seven channels require an explicit PCE instead.
        let channel_configuration = if channels == 8 { 7 } else { channels };
        let head = (2u32 << 11) | ((index as u32) << 7) | ((channel_configuration as u32) << 3);
        Ok(AacConfig {
            sample_rate,
            channels,
            audio_specific_config: vec![(head >> 8) as u8, (head & 0xFF) as u8],
        })
    }
}

/// The audio track an MP4 file carries.
#[derive(Clone, Debug, PartialEq)]
pub enum Mp4AudioTrack {
    /// Frames of AAC already encoded, with the configuration that describes
    /// them.
    Aac {
        /// The encoded frames, in order.
        frames: Vec<Vec<u8>>,
        /// The configuration that describes the frames.
        config: AacConfig,
    },
    /// Encoded AAC frames whose final packet contains padding beyond the
    /// number of source samples. The presentation timeline ends at the exact
    /// source frame count.
    AacTimed {
        frames: Vec<Vec<u8>>,
        config: AacConfig,
        source_frames: u64,
    },
    /// Uncompressed sound, with the number of frames one stored sample holds.
    Pcm {
        /// The sound the track carries.
        buffer: AudioBuffer,
        /// How many frames of sound one stored sample holds.
        block_frames: u64,
    },
}

/// One named sound track in an audio-only MP4 file.
#[derive(Clone, Debug, PartialEq)]
pub struct NamedAudioTrack {
    pub track: Mp4AudioTrack,
    pub language: [u8; 3],
    pub default: bool,
}

/// Build the bytes of an MP4 file carrying an audio track.
///
/// The file is laid out the way a player expects it: the type of the file,
/// the movie that describes the track, and then the sound itself.
pub fn build_mp4(track: &Mp4AudioTrack) -> R<Vec<u8>> {
    build_mp4_tracks(&[NamedAudioTrack {
        track: track.clone(),
        language: *b"und",
        default: true,
    }])
}

/// Build an audio-only MP4 with each supplied sound track preserved.
pub fn build_mp4_tracks(tracks: &[NamedAudioTrack]) -> R<Vec<u8>> {
    if tracks.is_empty() {
        return Err("the file holds no tracks".to_string());
    }
    let english = |track: &NamedAudioTrack| track.language.eq_ignore_ascii_case(b"eng");
    let first = tracks
        .iter()
        .position(|track| english(track) && track.default)
        .or_else(|| tracks.iter().position(english))
        .or_else(|| tracks.iter().position(|track| track.default))
        .unwrap_or(0);
    let ordered_tracks: Vec<&NamedAudioTrack> = std::iter::once(&tracks[first])
        .chain(
            tracks
                .iter()
                .enumerate()
                .filter_map(|(index, track)| (index != first).then_some(track)),
        )
        .collect();
    let mut prepared = Vec::with_capacity(tracks.len());
    for named in &ordered_tracks {
        let (media, sizes, sample_delta, sample_entry, media_timescale, media_duration) =
            prepare_mp4_track(&named.track)?;
        prepared.push((
            media,
            sizes,
            sample_delta,
            sample_entry,
            media_timescale,
            media_duration,
        ));
    }
    let movie_timescale = 1000u32;
    let movie_duration = prepared
        .iter()
        .map(|(_, _, _, _, rate, duration)| {
            (duration * u64::from(movie_timescale) / u64::from(*rate)) as u32
        })
        .max()
        .unwrap_or(0);
    let mut media = Vec::new();
    let mut offsets = Vec::with_capacity(tracks.len());
    for (payload, _, _, _, _, _) in &prepared {
        offsets.push(media.len() as u64);
        media.extend_from_slice(payload);
    }
    let ftyp = file_type_box();
    let large_media = media.len() as u64 + 8 > u64::from(u32::MAX);
    let mdat_header = if large_media { 16 } else { 8 };
    let make_movie = |base: u64, co64: bool| {
        let mut body = movie_header(movie_duration, movie_timescale, (tracks.len() + 1) as u32);
        for (index, (_, sizes, delta, entry, rate, duration)) in prepared.iter().enumerate() {
            body.extend_from_slice(&track_box(
                *duration,
                *rate,
                entry,
                sizes,
                *delta,
                match &ordered_tracks[index].track {
                    Mp4AudioTrack::Pcm {
                        buffer,
                        block_frames,
                    } => Some((buffer.frames() % *block_frames) as u32).filter(|&n| n > 0),
                    Mp4AudioTrack::Aac { .. } => None,
                    Mp4AudioTrack::AacTimed { source_frames, .. } => {
                        Some((source_frames % 1024) as u32).filter(|&n| n > 0)
                    }
                },
                (index + 1) as u32,
                ordered_tracks[index].language,
                index == 0,
                base + offsets[index],
                co64,
            ));
        }
        box_of(b"moov", &body)
    };
    let provisional = make_movie(0, false);
    let use_co64 = ftyp.len() as u64 + provisional.len() as u64 + mdat_header + media.len() as u64
        > u64::from(u32::MAX);
    let sized = make_movie(0, use_co64);
    let media_base = ftyp.len() as u64 + sized.len() as u64 + mdat_header;
    let movie = make_movie(media_base, use_co64);
    let mut file = ftyp;
    file.extend_from_slice(&movie);
    if large_media {
        file.extend_from_slice(&1u32.to_be_bytes());
        file.extend_from_slice(b"mdat");
        file.extend_from_slice(&(media.len() as u64 + 16).to_be_bytes());
        file.extend_from_slice(&media);
    } else {
        file.extend_from_slice(&media_box(&media));
    }
    Ok(file)
}

fn prepare_mp4_track(track: &Mp4AudioTrack) -> R<(Vec<u8>, Vec<u32>, u32, Vec<u8>, u32, u64)> {
    let (media, sizes, sample_delta, sample_entry, media_timescale) = match track {
        Mp4AudioTrack::Aac { frames, config } | Mp4AudioTrack::AacTimed { frames, config, .. } => {
            if frames.is_empty() {
                return Err("the track holds no frames".to_string());
            }
            if config.sample_rate == 0 || config.channels == 0 || config.channels > 8 {
                return Err(
                    "the AAC configuration has an invalid rate or channel count".to_string()
                );
            }
            if config.audio_specific_config.len() < 2 {
                return Err("the AAC configuration has no complete AudioSpecificConfig".to_string());
            }
            let channel_configuration = (config.audio_specific_config[1] >> 3) & 0x0f;
            if config.channels == 7
                && (channel_configuration != 0 || config.audio_specific_config.len() == 2)
            {
                return Err(
                    "seven AAC channels require a program configuration element".to_string()
                );
            }
            if config.channels == 8 && channel_configuration != 7 && channel_configuration != 0 {
                return Err("eight AAC channels require configuration seven or a program configuration element".to_string());
            }
            let mut media = Vec::new();
            let mut sizes = Vec::with_capacity(frames.len());
            for frame in frames {
                sizes.push(frame.len() as u32);
                media.extend_from_slice(frame);
            }
            let entry = aac_sample_entry(config)?;
            (media, sizes, 1024u32, entry, config.sample_rate)
        }
        Mp4AudioTrack::Pcm {
            buffer,
            block_frames,
        } => {
            if buffer.frames() == 0 {
                return Err("the track holds no frames".to_string());
            }
            if *block_frames == 0 {
                return Err("a stored sample holds no frames".to_string());
            }
            let media = match buffer.format() {
                SampleFormat::Float32 => buffer
                    .samples
                    .iter()
                    .flat_map(|sample| (*sample as f32).to_be_bytes())
                    .collect(),
                SampleFormat::Int24 => buffer
                    .to_i24()
                    .iter()
                    .flat_map(|sample| sample.to_be_bytes()[1..4].to_vec())
                    .collect(),
                SampleFormat::Int16 => buffer.to_pcm_bytes(),
            };
            let frames = buffer.frames();
            let blocks = frames.div_ceil(*block_frames);
            let mut sizes = Vec::with_capacity(blocks as usize);
            for block in 0..blocks {
                let held = (*block_frames).min(frames - block * *block_frames);
                sizes.push(
                    (held as usize * buffer.channels() * buffer.format().bytes_per_sample()) as u32,
                );
            }
            let entry = pcm_sample_entry(buffer)?;
            (
                media,
                sizes,
                *block_frames as u32,
                entry,
                buffer.sample_rate(),
            )
        }
    };

    let media_duration = match track {
        Mp4AudioTrack::Pcm { buffer, .. } => buffer.frames(),
        Mp4AudioTrack::Aac { .. } => sizes.len() as u64 * u64::from(sample_delta),
        Mp4AudioTrack::AacTimed { source_frames, .. } => {
            let packets = sizes.len() as u64;
            if *source_frames == 0
                || *source_frames > packets.saturating_mul(1024)
                || *source_frames <= (packets - 1).saturating_mul(1024)
            {
                return Err("AAC source frame count does not fit the encoded packets".to_string());
            }
            *source_frames
        }
    };
    Ok((
        media,
        sizes,
        sample_delta,
        sample_entry,
        media_timescale,
        media_duration,
    ))
}

/// Write an MP4 file carrying an audio track.
pub fn write_mp4(path: &Path, track: &Mp4AudioTrack) -> R<()> {
    write_mp4_tracks(
        path,
        &[NamedAudioTrack {
            track: track.clone(),
            language: *b"und",
            default: true,
        }],
    )
}

/// Write an audio-only MP4 containing every supplied track.
pub fn write_mp4_tracks(path: &Path, tracks: &[NamedAudioTrack]) -> R<()> {
    let mut bytes = build_mp4_tracks(tracks)?;
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("m4r"))
    {
        bytes[8..12].copy_from_slice(b"M4R ");
        bytes[16..20].copy_from_slice(b"M4R ");
    } else if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("mp4"))
    {
        bytes[8..12].copy_from_slice(b"isom");
        bytes[16..20].copy_from_slice(b"isom");
    }
    std::fs::write(path, bytes)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))
}

/// The box that says what kind of file this is.
fn file_type_box() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"M4A ");
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(b"M4A ");
    body.extend_from_slice(b"isom");
    box_of(b"ftyp", &body)
}

/// The box that holds the sound.
fn media_box(media: &[u8]) -> Vec<u8> {
    let mut body = Vec::with_capacity(media.len() + 8);
    body.extend_from_slice(media);
    box_of(b"mdat", &body)
}

/// The header of the movie: how long it runs and what it holds.
fn movie_header(duration: u32, timescale: u32, next_track_id: u32) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&timescale.to_be_bytes());
    body.extend_from_slice(&duration.to_be_bytes());
    body.extend_from_slice(&0x0001_0000u32.to_be_bytes());
    body.extend_from_slice(&0x0100u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]);
    body.extend_from_slice(&identity_matrix());
    body.extend_from_slice(&[0u8; 24]);
    body.extend_from_slice(&next_track_id.to_be_bytes());
    box_of(b"mvhd", &body)
}

/// The matrix that leaves a picture the size it is.
fn identity_matrix() -> [u8; 36] {
    let values = [
        0x0001_0000u32,
        0,
        0,
        0,
        0x0001_0000u32,
        0,
        0,
        0,
        0x4000_0000u32,
    ];
    let mut out = [0u8; 36];
    for (index, value) in values.iter().enumerate() {
        out[index * 4..(index + 1) * 4].copy_from_slice(&value.to_be_bytes());
    }
    out
}

/// The track of the movie: the sound inside it.
fn track_box(
    media_duration: u64,
    media_timescale: u32,
    sample_entry: &[u8],
    sizes: &[u32],
    sample_delta: u32,
    last_delta: Option<u32>,
    track_id: u32,
    language: [u8; 3],
    default: bool,
    chunk_offset: u64,
    co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    let track_duration = (media_duration.saturating_mul(1000) / u64::from(media_timescale))
        .min(u64::from(u32::MAX)) as u32;
    body.extend_from_slice(&track_header(track_duration, track_id, default));
    body.extend_from_slice(&media_box_body(
        media_duration,
        media_timescale,
        sample_entry,
        sizes,
        sample_delta,
        last_delta,
        language,
        chunk_offset,
        co64,
    ));
    box_of(b"trak", &body)
}

/// The header of the track: how long it runs and what it holds.
fn track_header(duration: u32, track_id: u32, default: bool) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(
        &(if default {
            0x0000_0007u32
        } else {
            0x0000_0006u32
        })
        .to_be_bytes(),
    );
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&track_id.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&duration.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]);
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0x0100u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&identity_matrix());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    box_of(b"tkhd", &body)
}

/// The media of the track: the sound inside it.
fn media_box_body(
    media_duration: u64,
    media_timescale: u32,
    sample_entry: &[u8],
    sizes: &[u32],
    sample_delta: u32,
    last_delta: Option<u32>,
    language: [u8; 3],
    chunk_offset: u64,
    co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&media_header(media_duration, media_timescale, language));
    body.extend_from_slice(&handler_box());
    body.extend_from_slice(&media_information_box(
        sample_entry,
        sizes,
        sample_delta,
        last_delta,
        chunk_offset,
        co64,
    ));
    box_of(b"mdia", &body)
}

/// The header of the media: how long it runs and what it holds.
fn media_header(duration: u64, timescale: u32, language: [u8; 3]) -> Vec<u8> {
    let mut body = Vec::new();
    let large = duration > u64::from(u32::MAX);
    body.extend_from_slice(&(if large { 0x0100_0000u32 } else { 0u32 }).to_be_bytes());
    if large {
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&duration.to_be_bytes());
    } else {
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&(duration as u32).to_be_bytes());
    }
    let pack = |letter: u8| u16::from(letter.to_ascii_lowercase().saturating_sub(b'`') & 31);
    let code = (pack(language[0]) << 10) | (pack(language[1]) << 5) | pack(language[2]);
    body.extend_from_slice(&code.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    box_of(b"mdhd", &body)
}

/// The box that says what the media holds.
fn handler_box() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(b"soun");
    body.extend_from_slice(&[0u8; 12]);
    body.push(0);
    box_of(b"hdlr", &body)
}

/// The information box: the table of the samples of the sound.
fn media_information_box(
    sample_entry: &[u8],
    sizes: &[u32],
    sample_delta: u32,
    last_delta: Option<u32>,
    chunk_offset: u64,
    co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&sound_header());
    body.extend_from_slice(&data_information_box());
    body.extend_from_slice(&sample_table(
        sample_entry,
        sizes,
        sample_delta,
        last_delta,
        chunk_offset,
        co64,
    ));
    box_of(b"minf", &body)
}

/// The header of the sound: where it sits between the channels.
fn sound_header() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    box_of(b"smhd", &body)
}

/// The box that says where the sound comes from.
fn data_information_box() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&box_of(b"url ", &0x0000_0001u32.to_be_bytes()));
    box_of(b"dinf", &box_of(b"dref", &body))
}

/// The table of the samples of the sound.
fn sample_table(
    sample_entry: &[u8],
    sizes: &[u32],
    sample_delta: u32,
    last_delta: Option<u32>,
    chunk_offset: u64,
    co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&sample_description(sample_entry));
    body.extend_from_slice(&time_to_sample(
        sizes.len() as u32,
        sample_delta,
        last_delta,
    ));
    body.extend_from_slice(&sample_to_chunk(sizes.len() as u32));
    body.extend_from_slice(&sample_sizes(sizes));
    body.extend_from_slice(&chunk_offsets(chunk_offset, co64));
    box_of(b"stbl", &body)
}

/// The box that describes the kind of sound.
fn sample_description(sample_entry: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(sample_entry);
    box_of(b"stsd", &body)
}

/// The box that says how long every sample runs.
fn time_to_sample(count: u32, delta: u32, last_delta: Option<u32>) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    let has_full = count > u32::from(last_delta.is_some());
    body.extend_from_slice(&(u32::from(has_full) + u32::from(last_delta.is_some())).to_be_bytes());
    if has_full {
        body.extend_from_slice(&(count - u32::from(last_delta.is_some())).to_be_bytes());
        body.extend_from_slice(&delta.to_be_bytes());
    }
    if let Some(final_delta) = last_delta {
        body.extend_from_slice(&1u32.to_be_bytes());
        body.extend_from_slice(&final_delta.to_be_bytes());
    }
    box_of(b"stts", &body)
}

/// The box that says how the samples are held in chunks.
fn sample_to_chunk(count: u32) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    body.extend_from_slice(&count.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    box_of(b"stsc", &body)
}

/// The box that says how big every sample is.
fn sample_sizes(sizes: &[u32]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(sizes.len() as u32).to_be_bytes());
    for size in sizes {
        body.extend_from_slice(&size.to_be_bytes());
    }
    box_of(b"stsz", &body)
}

/// The box that says where the chunks of sound start.
fn chunk_offsets(offset: u64, co64: bool) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    if co64 {
        body.extend_from_slice(&offset.to_be_bytes());
        box_of(b"co64", &body)
    } else {
        body.extend_from_slice(&(offset as u32).to_be_bytes());
        box_of(b"stco", &body)
    }
}

/// The sample entry of an AAC track.
fn aac_sample_entry(config: &AacConfig) -> R<Vec<u8>> {
    if config.audio_specific_config.is_empty() {
        return Err("the track carries no configuration".to_string());
    }
    let mut body = Vec::new();
    body.extend_from_slice(&[0u8; 6]);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]);
    body.extend_from_slice(&(config.channels as u16).to_be_bytes());
    body.extend_from_slice(&16u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    // Audio sample entry v0 has only a 16.16 rate field. For higher AAC
    // rates the AudioSpecificConfig and mdhd clock carry the exact rate.
    let entry_rate = if config.sample_rate > u16::MAX as u32 {
        0
    } else {
        config.sample_rate
    };
    body.extend_from_slice(&(entry_rate << 16).to_be_bytes());
    body.extend_from_slice(&decoder_config(config));
    Ok(sample_entry(b"mp4a", &body))
}

/// The sample entry of an uncompressed track.
fn pcm_sample_entry(buffer: &AudioBuffer) -> R<Vec<u8>> {
    let mut body = Vec::new();
    body.extend_from_slice(&[0u8; 6]);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]);
    body.extend_from_slice(&(buffer.channels() as u16).to_be_bytes());
    body.extend_from_slice(&(buffer.format().bits_per_sample() as u16).to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    let entry_rate = if buffer.sample_rate() > u16::MAX as u32 {
        0
    } else {
        buffer.sample_rate()
    };
    body.extend_from_slice(&(entry_rate << 16).to_be_bytes());
    let code = match buffer.format() {
        SampleFormat::Float32 => b"fl32",
        SampleFormat::Int16 => b"sowt",
        SampleFormat::Int24 => b"in24",
    };
    Ok(sample_entry(code, &body))
}

/// The box that describes the codec of an AAC track.
///
/// The box holds the description of the elementary stream: the identity of
/// the stream, the description of the decoder and the configuration that
/// tells the decoder how to read the frames.
fn decoder_config(config: &AacConfig) -> Vec<u8> {
    let mut specific = Vec::new();
    specific.push(0x05);
    specific.extend_from_slice(&descriptor_length(config.audio_specific_config.len()));
    specific.extend_from_slice(&config.audio_specific_config);

    let mut decoder = Vec::new();
    decoder.push(0x04);
    decoder.extend_from_slice(&descriptor_length(13 + specific.len()));
    decoder.push(0x40);
    decoder.push(0x15);
    decoder.extend_from_slice(&[0u8; 3]);
    decoder.extend_from_slice(&config.sample_rate.to_be_bytes());
    decoder.extend_from_slice(&config.sample_rate.to_be_bytes());
    decoder.extend_from_slice(&specific);

    let mut descriptor = Vec::new();
    descriptor.push(0x03);
    descriptor.extend_from_slice(&descriptor_length(3 + decoder.len() + 3));
    descriptor.extend_from_slice(&2u16.to_be_bytes());
    descriptor.push(0x00);
    descriptor.extend_from_slice(&decoder);
    descriptor.extend_from_slice(&[0x06, 0x01, 0x02]);

    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&descriptor);
    box_of(b"esds", &body)
}

/// The length of a descriptor, in the form the standard gives it.
fn descriptor_length(length: usize) -> Vec<u8> {
    let mut out = Vec::new();
    let mut value = length;
    loop {
        let mut byte = (value & 0x7F) as u8;
        value >>= 7;
        if value > 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if value == 0 {
            break;
        }
    }
    out
}

/// A sample entry: the box that says what one sample of sound is.
fn sample_entry(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    box_of(kind, body)
}

/// One box of a file: its size, its kind and what it holds.
fn box_of(kind: &[u8; 4], body: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(&((body.len() + 8) as u32).to_be_bytes());
    out.extend_from_slice(kind);
    out.extend_from_slice(body);
    out
}
