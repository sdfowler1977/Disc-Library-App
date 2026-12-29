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

use std::io::{Seek, SeekFrom, Write};
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Duration;

#[path = "audio_waveform_editor/flac.rs"]
mod flac;
pub use flac::{decode_flac, looks_like_flac, probe_flac_header, read_flac, FlacStreamSummary};
#[path = "audio_waveform_editor/mp3.rs"]
mod mp3;
pub use mp3::{build_mp3, write_mp3, write_mp3_to_writer, Mp3StreamStats};

/// The result of an operation the module can refuse.
pub type R<T> = Result<T, String>;

// ---------------------------------------------------------------------------
// R16 resource-budget admission & streaming helpers
// ---------------------------------------------------------------------------

static WAVEFORM_BUDGET_SEQ: AtomicU64 = AtomicU64::new(1);

/// RAII residency guard that admits an audio waveform working-set allocation
/// against the active R16 `memory_budget` ledger (Standard 50%, Performance,
/// or YOLO uncapped) and unconditionally releases it on drop.
pub struct WaveformBudgetGuard {
    slot_name: String,
    admitted_bytes: u64,
}

impl WaveformBudgetGuard {
    /// Admit `system_bytes` into the shared R16 residency ledger.
    ///
    /// In Standard and Performance modes a request that exceeds the active
    /// ceiling fails cleanly before allocation without disturbing resident
    /// modules. In YOLO mode software caps are lifted (`UNBOUNDED_CEILING`),
    /// while residency is still tracked and cleaned up on drop.
    pub fn admit(label: &str, system_bytes: u64) -> R<Self> {
        let seq = WAVEFORM_BUDGET_SEQ.fetch_add(1, Ordering::Relaxed);
        let slot_name = format!("audio_waveform:{label}:{seq}");
        match disc_library::memory_budget::load_shared(&slot_name, system_bytes, 0) {
            Ok(_) => Ok(Self {
                slot_name,
                admitted_bytes: system_bytes,
            }),
            Err(fail) => {
                let mode = disc_library::memory_budget::shared_config().mode.label();
                Err(format!(
                    "Audio waveform memory budget exceeded in {mode} mode: \
                     requested {} bytes for {label}, active ceiling is {} bytes \
                     ({} bytes resident). Raise memory_budget.ceiling_bytes, switch \
                     to Performance or YOLO mode, or process a smaller span.",
                    fail.system_bytes, fail.ceiling, fail.resident
                ))
            }
        }
    }

    /// The bytes admitted under this guard.
    pub fn admitted_bytes(&self) -> u64 {
        self.admitted_bytes
    }

    /// Resize the admitted residency for this guard cleanly (releasing and
    /// re-admitting atomically; if the new size does not fit, the previous
    /// admission is restored and an error is returned).
    pub fn resize(&mut self, new_bytes: u64) -> R<()> {
        if new_bytes == self.admitted_bytes {
            return Ok(());
        }
        let prev = self.admitted_bytes;
        let _ = disc_library::memory_budget::unload_shared(&self.slot_name);
        match disc_library::memory_budget::load_shared(&self.slot_name, new_bytes, 0) {
            Ok(_) => {
                self.admitted_bytes = new_bytes;
                Ok(())
            }
            Err(fail) => {
                let _ = disc_library::memory_budget::load_shared(&self.slot_name, prev, 0);
                let mode = disc_library::memory_budget::shared_config().mode.label();
                Err(format!(
                    "Audio waveform memory budget exceeded in {mode} mode: \
                     requested {} bytes, active ceiling is {} bytes ({} bytes resident).",
                    fail.system_bytes, fail.ceiling, fail.resident
                ))
            }
        }
    }
}

impl Drop for WaveformBudgetGuard {
    fn drop(&mut self) {
        let _ = disc_library::memory_budget::unload_shared(&self.slot_name);
    }
}

/// Estimate the resident RAM bytes required to hold a decoded `AudioBuffer`
/// of `frames` frames across `channels` channels (`f64` internal storage).
pub fn estimate_decoded_buffer_bytes(frames: u64, channels: usize) -> R<u64> {
    frames
        .checked_mul(channels as u64)
        .and_then(|samples| samples.checked_mul(std::mem::size_of::<f64>() as u64))
        .ok_or_else(|| "audio buffer byte size overflow".to_string())
}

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
    /// Signed integer samples in the range -2147483648 to 2147483647.
    Int32,
}

impl SampleFormat {
    /// How many bits one sample of this format carries.
    pub fn bits_per_sample(self) -> u32 {
        match self {
            Self::Float32 => 32,
            Self::Int16 => 16,
            Self::Int24 => 24,
            Self::Int32 => 32,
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
            Self::Int32 => 2147483648.0,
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
            Self::Int32 => "int32",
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
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(samples.len())
            .map_err(|_| "unable to allocate memory for Float32 audio buffer".to_string())?;
        storage.extend(samples.iter().map(|&value| value as f64));
        Ok(AudioBuffer {
            samples: storage,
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
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(samples.len())
            .map_err(|_| "unable to allocate memory for Int16 audio buffer".to_string())?;
        storage.extend(samples.iter().map(|&value| value as f64));
        Ok(AudioBuffer {
            samples: storage,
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
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(samples.len())
            .map_err(|_| "unable to allocate memory for Int24 audio buffer".to_string())?;
        storage.extend(samples.iter().map(|&value| value as f64));
        Ok(AudioBuffer {
            samples: storage,
            ..buffer
        })
    }

    /// A block of sound from thirty-two-bit signed integer samples.
    ///
    /// Every 32-bit signed integer (`i32::MIN..=i32::MAX`) is represented
    /// exactly inside IEEE 754 `f64` (53-bit significand), so lossless 32-bit
    /// FLAC and PCM sources keep every bit through unedited exports.
    pub fn from_i32(samples: &[i32], channels: usize, sample_rate: u32) -> R<AudioBuffer> {
        let buffer = AudioBuffer::new(sample_rate, channels, SampleFormat::Int32)?;
        if !samples.len().is_multiple_of(channels) {
            return Err(format!(
                "{} samples do not form whole frames of {channels} channels",
                samples.len()
            ));
        }
        let mut storage = Vec::new();
        storage
            .try_reserve_exact(samples.len())
            .map_err(|_| "unable to allocate memory for Int32 audio buffer".to_string())?;
        storage.extend(samples.iter().map(|&value| value as f64));
        Ok(AudioBuffer {
            samples: storage,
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
        if self.format == SampleFormat::Int24 {
            return self
                .samples
                .iter()
                .map(|&value| value.round().clamp(-8388608.0, 8388607.0) as i32)
                .collect();
        }
        let scale = self.format.full_scale_units();
        self.samples
            .iter()
            .map(|&value| quantize(value / scale, 8388608.0, 8388607.0) as i32)
            .collect()
    }

    /// The samples of the block as thirty-two-bit signed integers.
    ///
    /// When the buffer already stores `SampleFormat::Int32`, every integer
    /// sample is returned bit-for-bit without scaling through `f32`.
    pub fn to_i32(&self) -> Vec<i32> {
        if self.format == SampleFormat::Int32 {
            return self
                .samples
                .iter()
                .map(|&value| {
                    let rounded = value.round();
                    if rounded <= -2147483648.0 {
                        i32::MIN
                    } else if rounded >= 2147483647.0 {
                        i32::MAX
                    } else {
                        rounded as i32
                    }
                })
                .collect();
        }
        let scale = self.format.full_scale_units();
        self.samples
            .iter()
            .map(|&value| quantize(value / scale, 2147483648.0, 2147483647.0) as i32)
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
            SampleFormat::Int32 => {
                for value in self.to_i32() {
                    out.extend_from_slice(&value.to_le_bytes());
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
            (Self::EqualPower, FadeDirection::Out) => (std::f64::consts::FRAC_PI_2 * (1.0 - position)).sin(),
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
    let blocks = traces.iter().map(|trace| trace.blocks.len()).max().unwrap_or(0);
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
    let true_peak = traces.iter().map(|trace| trace.true_peak).fold(0.0f64, f64::max);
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
const PUBLISHED_RUMBLE: [f64; 5] = [
    1.0,
    -2.0,
    1.0,
    -1.99004745483398,
    0.99007225036621,
];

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
        let y = self.b0 * x + self.b1 * self.x1 + self.b2 * self.x2 - self.a1 * self.y1 - self.a2 * self.y2;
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
            let window = bessel_zero(OVERSAMPLE_WINDOW * (1.0 - edge * edge).max(0.0).sqrt()) / scale;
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

/// Analysis window duration in milliseconds for windowed RMS silence detection.
const SILENCE_WINDOW_MS: f64 = 10.0;

/// Two-stack sliding sum of nonnegative values with O(1) amortized push/pop
/// and zero subtractive cancellation.
struct SlidingSum {
    front: Vec<(f64, f64)>,
    back: Vec<(f64, f64)>,
}

impl SlidingSum {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            front: Vec::with_capacity(capacity),
            back: Vec::with_capacity(capacity),
        }
    }

    fn push(&mut self, value: f64) {
        let running = self.back.last().map_or(0.0, |entry| entry.1) + value;
        self.back.push((value, running));
    }

    fn pop(&mut self) {
        if self.front.is_empty() {
            let mut running = 0.0;
            while let Some((value, _)) = self.back.pop() {
                running += value;
                self.front.push((value, running));
            }
        }
        self.front.pop();
    }

    fn sum(&self) -> f64 {
        self.front.last().map_or(0.0, |entry| entry.1)
            + self.back.last().map_or(0.0, |entry| entry.1)
    }
}

/// The windowed RMS energy envelope of every frame of a region, as a fraction
/// of full scale.
///
/// Each 10 ms analysis window computes the per-channel RMS energy and takes the
/// loudest channel. Every frame takes the minimum of the causal window ending
/// at that frame and the anti-causal window starting at that frame, so
/// continuous tones never break at zero-crossings while true silence boundaries
/// are preserved without smearing silent frames into adjacent sound.
fn frame_levels(buffer: &AudioBuffer, region: Region) -> R<Vec<f64>> {
    let (start, _end) = buffer.region_bounds(region)?;
    let channels = buffer.channels();
    let scale = buffer.format.full_scale_units();
    let frames = region.len() as usize;
    if frames == 0 {
        return Ok(Vec::new());
    }
    let window = ((buffer.sample_rate as f64 * SILENCE_WINDOW_MS / 1000.0).round() as usize)
        .clamp(1, frames);
    let window_count = frames - window + 1;
    let inv_window = 1.0 / window as f64;
    let mut window_rms = vec![0.0f64; window_count];

    for channel in 0..channels {
        let mut sum = SlidingSum::with_capacity(window);
        for frame in 0..window {
            let norm = buffer.samples[start + frame * channels + channel] / scale;
            sum.push(norm * norm);
        }
        let rms0 = (sum.sum() * inv_window).sqrt();
        if rms0 > window_rms[0] {
            window_rms[0] = rms0;
        }
        for w in 1..window_count {
            sum.pop();
            let norm = buffer.samples[start + (w + window - 1) * channels + channel] / scale;
            sum.push(norm * norm);
            let rms = (sum.sum() * inv_window).sqrt();
            if rms > window_rms[w] {
                window_rms[w] = rms;
            }
        }
    }

    let max_window = window_count - 1;
    let mut levels = Vec::with_capacity(frames);
    for frame in 0..frames {
        let left = (frame + 1).saturating_sub(window);
        let right = frame.min(max_window);
        levels.push(window_rms[left].min(window_rms[right]));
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
                let mut kept = buffer.slice(Region::new(0, region.start())?)?;
                kept.samples.extend_from_slice(block.samples());
                kept.samples.extend_from_slice(
                    &buffer.samples[(region.end() as usize * buffer.channels())..],
                );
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
        let gain = 10f64.powf(decibels / 20.0);
        self.commit(|state| {
            let buffer = &mut state.segments[segment];
            apply_gain_to_region(buffer, region, gain);
            Ok(())
        })
    }

    /// Take the direct-current offset out of the sound of a region.
    pub fn remove_dc_offset(&mut self, segment: usize, region: Region) -> R<()> {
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
        FadeDirection::In => 0,
        FadeDirection::Out => span - frames,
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
            handles.push(scope.spawn(move || {
                part.iter().map(|&index| work(index)).collect::<Vec<T>>()
            }));
        }
        for handle in handles {
            parts.push(handle.join().expect("a worker thread finishes its share"));
        }
    });
    parts.into_iter().flatten().collect()
}

/// How many threads a piece of work is split across under R4 and R16.
pub(crate) fn worker_count(count: usize) -> usize {
    let policy = disc_library::memory_budget::shared_policy();
    let cores = disc_library::memory_budget::host_cpu_cores();
    let limit = if policy.mode.is_yolo() {
        cores
    } else {
        cores
    };
    limit.min(count).max(1)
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
    let window_frames = frames_for(settings.target_duration.as_secs_f64() * 1000.0, buffer.sample_rate());
    if window_frames == 0 {
        return Err("the target length is shorter than one frame".to_string());
    }
    let rate = buffer.sample_rate() as f64;
    if let Some(start) = settings.start {
        // The caller chose where the cut starts, so the window starts there
        // and no search is made.
        let total_seconds = frames as f64 / rate;
        if start.as_secs_f64() >= total_seconds {
            return Err(format!(
                "the cut starts at {start:?} but the soundtrack holds only {} frames",
                frames
            ));
        }
        if (start + settings.target_duration).as_secs_f64() > total_seconds + 1e-6 {
            return Err(
                "start_seconds plus ringtone_seconds exceeds the duration of the source"
                    .to_string(),
            );
        }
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
const BITRATE_MPEG2: [u32; 15] = [
    0, 8, 16, 24, 32, 40, 48, 56, 64, 80, 96, 112, 128, 144, 160,
];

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
            let samples_per_frame = if version == Mp3Version::Mpeg1 { 144 } else { 72 };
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

/// Whether an MPEG Layer III frame is a non-audio Xing, Info, or VBRI metadata header frame.
pub fn is_mp3_xing_or_vbri_frame(bytes: &[u8], frame: &Mp3Frame) -> bool {
    if frame.layer != 3 || frame.offset.saturating_add(frame.length) > bytes.len() {
        return false;
    }
    let raw = &bytes[frame.offset..frame.offset + frame.length];
    if raw.len() < 16 {
        return false;
    }
    let side_info_len = mp3_side_info_len(frame.version, frame.channels);
    let off_no_crc = 4 + side_info_len;
    if raw.len() >= off_no_crc + 8 && matches!(&raw[off_no_crc..off_no_crc + 4], b"Xing" | b"Info")
    {
        return true;
    }
    let has_crc = (raw[1] & 0x01) == 0;
    let off_crc = 6 + side_info_len;
    if has_crc
        && raw.len() >= off_crc + 8
        && matches!(&raw[off_crc..off_crc + 4], b"Xing" | b"Info")
    {
        return true;
    }
    raw.len() >= 40 && &raw[36..40] == b"VBRI"
}

fn mp3_side_info_len(version: Mp3Version, channels: usize) -> usize {
    match (version, channels) {
        (Mp3Version::Mpeg1, 1) => 17,
        (Mp3Version::Mpeg1, _) => 32,
        (_, 1) => 9,
        (_, _) => 17,
    }
}

fn split_mp3_header_and_audio_frames<'a>(
    bytes: &[u8],
    frames: &'a [Mp3Frame],
) -> (Option<Mp3Frame>, &'a [Mp3Frame]) {
    if frames.len() > 1 && is_mp3_xing_or_vbri_frame(bytes, &frames[0]) {
        (Some(frames[0]), &frames[1..])
    } else {
        (None, frames)
    }
}

fn build_clean_xing_frame(
    template: &Mp3Frame,
    audio_frame_count: usize,
    audio_bytes_len: usize,
) -> Vec<u8> {
    let ver_bits: u32 = match template.version {
        Mp3Version::Mpeg25 => 0b00,
        Mp3Version::Mpeg2 => 0b10,
        Mp3Version::Mpeg1 => 0b11,
    };
    let rate_row = match template.version {
        Mp3Version::Mpeg1 => 0,
        Mp3Version::Mpeg2 => 1,
        Mp3Version::Mpeg25 => 2,
    };
    let rate_idx = SAMPLE_RATES[rate_row]
        .iter()
        .position(|&r| r == template.sample_rate)
        .unwrap_or(0) as u32;
    let ch_mode: u32 = if template.channels == 1 { 0b11 } else { 0b00 };
    // Bitrate index 9 (128 kbps MPEG-1, 80 kbps MPEG-2/2.5), protection=1 (no CRC), padding=0.
    let bitrate_idx: u32 = 9;
    let bitrate_bps = match template.version {
        Mp3Version::Mpeg1 => BITRATE_MPEG1[bitrate_idx as usize] * 1000,
        _ => BITRATE_MPEG2[bitrate_idx as usize] * 1000,
    };
    let coeff = if template.version == Mp3Version::Mpeg1 {
        144
    } else {
        72
    };
    let frame_len = (coeff * bitrate_bps / template.sample_rate) as usize;
    let header: u32 = 0xFFE0_0000
        | (ver_bits << 19)
        | (0b01 << 17)
        | (1 << 16)
        | (bitrate_idx << 12)
        | (rate_idx << 10)
        | (ch_mode << 6);

    let mut frame = vec![0u8; frame_len];
    frame[0..4].copy_from_slice(&header.to_be_bytes());
    let tag_off = 4 + mp3_side_info_len(template.version, template.channels);
    if tag_off + 16 <= frame.len() {
        frame[tag_off..tag_off + 4].copy_from_slice(b"Xing");
        frame[tag_off + 4..tag_off + 8].copy_from_slice(&0x0000_0003u32.to_be_bytes());
        frame[tag_off + 8..tag_off + 12]
            .copy_from_slice(&(audio_frame_count as u32).to_be_bytes());
        frame[tag_off + 12..tag_off + 16]
            .copy_from_slice(&((frame_len + audio_bytes_len) as u32).to_be_bytes());
    }
    frame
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
/// without breaking the decoder that reads it. Any leading Xing/Info/VBRI
/// metadata header frame is stripped on CBR slices (or rewritten with the
/// sliced frame and byte counts on VBR slices) so probes report the sliced
/// duration rather than the original source duration.
pub fn slice_mp3_frames(bytes: &[u8], start: Duration, end: Duration) -> R<Mp3Cut> {
    if end < start {
        return Err(format!(
            "the span ends at {end:?} but starts at {start:?}"
        ));
    }
    let all_frames = walk_mp3_frames(bytes)?;
    let (meta_frame, frames) = split_mp3_header_and_audio_frames(bytes, &all_frames);
    let mut taken: Vec<Mp3Frame> = Vec::new();
    let mut position = Duration::ZERO;
    for frame in frames {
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
    let audio_slice = &bytes[first.offset..(last.offset + last.length)];
    let is_vbr = taken.iter().any(|frame| frame.bitrate_bps != first.bitrate_bps);
    let out_bytes = if meta_frame.is_some() && is_vbr {
        let mut out = build_clean_xing_frame(&first, taken.len(), audio_slice.len());
        out.extend_from_slice(audio_slice);
        out
    } else {
        audio_slice.to_vec()
    };
    let duration: Duration = taken.iter().map(|frame| frame.duration()).sum();
    Ok(Mp3Cut {
        bytes: out_bytes,
        start: position_before(frames, first.offset),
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
    if let Some(start) = settings.start {
        let all_frames = walk_mp3_frames(bytes)?;
        let (_, audio_frames) = split_mp3_header_and_audio_frames(bytes, &all_frames);
        let total: Duration = audio_frames.iter().map(|frame| frame.duration()).sum();
        if start >= total {
            return Err("start_seconds is beyond the end of the source".to_string());
        }
        if (start + settings.target_duration).as_secs_f64() > total.as_secs_f64() + 1e-6 {
            return Err(
                "start_seconds plus ringtone_seconds exceeds the duration of the source"
                    .to_string(),
            );
        }
    }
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
            96000, 88200, 64000, 48000, 44100, 32000, 24000, 22050, 16000, 12000, 11025, 8000,
            7350,
        ];
        let index = RATES
            .iter()
            .position(|&rate| rate == sample_rate)
            .ok_or_else(|| format!("the sample rate {sample_rate} is not one the standard names"))?;
        let chan_cfg: u32 = match channels {
            1..=6 => channels as u32,
            8 => 7,
            _ => return Err(format!("a track of {channels} channels cannot be described")),
        };
        // The object type of low-complexity AAC, the index of the sample
        // rate, the channel configuration and the three flags that follow.
        let head = (2u32 << 11) | ((index as u32) << 7) | (chan_cfg << 3);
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
    /// Lossless Apple Lossless (ALAC) track encoded directly from samples.
    Alac {
        /// The sound the track carries.
        buffer: AudioBuffer,
        /// Maximum frames of sound per ALAC packet (standard default: 4096).
        block_frames: u32,
    },
    /// Uncompressed sound, with the number of frames one stored sample holds.
    Pcm {
        /// The sound the track carries.
        buffer: AudioBuffer,
        /// How many frames of sound one stored sample holds.
        block_frames: u64,
    },
}

/// Build the bytes of an MP4/M4A/M4R file carrying an audio track.
///
/// The file is laid out the way a player expects it: the file type (`ftyp`),
/// the movie (`moov` with `mvhd`/`trak`/`mdia`/`minf`/`dinf`/`dref`/`stbl`),
/// and then the sound itself (`mdat`).
pub fn build_mp4(track: &Mp4AudioTrack) -> R<Vec<u8>> {
    let (media, sizes, stts_entries, media_duration, sample_entry, media_timescale) = match track {
        Mp4AudioTrack::Aac { frames, config } => {
            if frames.is_empty() {
                return Err("the track holds no frames".to_string());
            }
            if config.sample_rate == 0 {
                return Err("the track sample rate must be above zero".to_string());
            }
            let mut media = Vec::new();
            let mut sizes = Vec::with_capacity(frames.len());
            for frame in frames {
                let len = u32::try_from(frame.len())
                    .map_err(|_| "an encoded AAC frame exceeds MP4 size limits".to_string())?;
                sizes.push(len);
                media.extend_from_slice(frame);
            }
            let media_duration = frames.len() as u64 * 1024;
            let avg_bitrate_bps = if media_duration > 0 {
                ((media.len() as u128 * 8 * config.sample_rate as u128) / media_duration as u128)
                    .clamp(1, u32::MAX as u128) as u32
            } else {
                192_000
            };
            let max_frame_bytes = sizes.iter().copied().max().unwrap_or(0) as u128;
            let max_bitrate_bps = ((max_frame_bytes * 8 * config.sample_rate as u128) / 1024)
                .max(avg_bitrate_bps as u128)
                .min(u32::MAX as u128) as u32;
            let entry = aac_sample_entry(config, max_bitrate_bps, avg_bitrate_bps)?;
            let count = u32::try_from(sizes.len())
                .map_err(|_| "the track holds too many frames for MP4".to_string())?;
            (
                media,
                sizes,
                vec![(count, 1024u32)],
                media_duration,
                entry,
                config.sample_rate,
            )
        }
        Mp4AudioTrack::Alac {
            buffer,
            block_frames,
        } => {
            if buffer.frames() == 0 {
                return Err("the track holds no frames".to_string());
            }
            if *block_frames == 0 {
                return Err("an ALAC packet must hold at least one frame".to_string());
            }
            if buffer.channels() == 0 || buffer.channels() > 8 {
                return Err(format!(
                    "ALAC supports 1 to 8 channels, not {}",
                    buffer.channels()
                ));
            }
            let (media, sizes, stts_entries, bit_depth) =
                encode_alac_packets(buffer, *block_frames)?;
            let media_duration = buffer.frames();
            let max_frame_bytes = sizes.iter().copied().max().unwrap_or(0);
            let avg_bitrate_bps = if media_duration > 0 {
                ((media.len() as u128 * 8 * buffer.sample_rate() as u128)
                    / media_duration as u128)
                    .min(u32::MAX as u128) as u32
            } else {
                0
            };
            let entry = alac_sample_entry(
                buffer.sample_rate(),
                buffer.channels(),
                *block_frames,
                bit_depth,
                max_frame_bytes,
                avg_bitrate_bps,
            );
            (
                media,
                sizes,
                stts_entries,
                media_duration,
                entry,
                buffer.sample_rate(),
            )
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
            let media = buffer.to_pcm_bytes();
            let frames = buffer.frames();
            let blocks = frames.div_ceil(*block_frames);
            let mut sizes = Vec::with_capacity(blocks as usize);
            let mut stts_entries: Vec<(u32, u32)> = Vec::new();
            for block in 0..blocks {
                let held = (*block_frames).min(frames - block * *block_frames);
                sizes.push(
                    (held as usize * buffer.channels() * buffer.format().bytes_per_sample()) as u32,
                );
                let delta = held as u32;
                if let Some(last) = stts_entries.last_mut() {
                    if last.1 == delta {
                        last.0 += 1;
                    } else {
                        stts_entries.push((1, delta));
                    }
                } else {
                    stts_entries.push((1, delta));
                }
            }
            let entry = pcm_sample_entry(buffer)?;
            (
                media,
                sizes,
                stts_entries,
                frames,
                entry,
                buffer.sample_rate(),
            )
        }
    };

    let movie_timescale = 1000u32;
    let movie_duration = ((media_duration as u128 * movie_timescale as u128
        + (media_timescale as u128 / 2))
        / media_timescale as u128)
        .max(1)
        .min(u32::MAX as u128) as u32;

    let ftyp = file_type_box();
    // Measure exact `moov` size first (with 32-bit `stco` placeholder), then
    // rebuild with the exact `mdat` payload offset (upgrading to `co64` if
    // the file header + movie exceeds 4 GiB).
    let probe_track = track_box(
        movie_duration,
        media_duration,
        media_timescale,
        &sample_entry,
        &sizes,
        &stts_entries,
        0,
        false,
    );
    let probe_movie = movie_box(movie_duration, movie_timescale, &probe_track);
    let mdat_header_len = if media.len() as u64 + 8 > u32::MAX as u64 {
        16u64
    } else {
        8u64
    };
    let offset_32 = ftyp.len() as u64 + probe_movie.len() as u64 + mdat_header_len;
    let use_co64 = offset_32 > u32::MAX as u64;
    let media_offset = if use_co64 { offset_32 + 4 } else { offset_32 };

    let track = track_box(
        movie_duration,
        media_duration,
        media_timescale,
        &sample_entry,
        &sizes,
        &stts_entries,
        media_offset,
        use_co64,
    );
    let movie = movie_box(movie_duration, movie_timescale, &track);
    let mdat = media_box(&media);
    let mut file = Vec::with_capacity(ftyp.len() + movie.len() + mdat.len());
    file.extend_from_slice(&ftyp);
    file.extend_from_slice(&movie);
    file.extend_from_slice(&mdat);
    Ok(file)
}

/// Write an MP4/M4A/M4R file carrying an audio track.
pub fn write_mp4(path: &Path, track: &Mp4AudioTrack) -> R<()> {
    let bytes = build_mp4(track)?;
    std::fs::write(path, bytes)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))
}

/// The box that says what kind of file this is.
fn file_type_box() -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(b"M4A ");
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(b"M4A ");
    body.extend_from_slice(b"mp42");
    body.extend_from_slice(b"isom");
    box_of(b"ftyp", &body)
}

/// The box that holds the sound.
fn media_box(media: &[u8]) -> Vec<u8> {
    let total = media.len() as u64 + 8;
    if total > u32::MAX as u64 {
        let mut out = Vec::with_capacity(media.len() + 16);
        out.extend_from_slice(&1u32.to_be_bytes());
        out.extend_from_slice(b"mdat");
        out.extend_from_slice(&(media.len() as u64 + 16).to_be_bytes());
        out.extend_from_slice(media);
        out
    } else {
        box_of(b"mdat", media)
    }
}

/// The movie box: the header of the file and the track inside it.
fn movie_box(duration: u32, timescale: u32, track: &[u8]) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&movie_header(duration, timescale));
    body.extend_from_slice(track);
    box_of(b"moov", &body)
}

/// The header of the movie: how long it runs and what it holds.
fn movie_header(duration: u32, timescale: u32) -> Vec<u8> {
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
    body.extend_from_slice(&2u32.to_be_bytes());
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
#[allow(clippy::too_many_arguments)]
fn track_box(
    movie_duration: u32,
    media_duration: u64,
    media_timescale: u32,
    sample_entry: &[u8],
    sizes: &[u32],
    stts_entries: &[(u32, u32)],
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&track_header(movie_duration));
    body.extend_from_slice(&media_box_body(
        media_duration,
        media_timescale,
        sample_entry,
        sizes,
        stts_entries,
        chunk_offset,
        use_co64,
    ));
    box_of(b"trak", &body)
}

/// The header of the track: how long it runs and what it holds.
fn track_header(duration: u32) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0x0000_0003u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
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
    stts_entries: &[(u32, u32)],
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&media_header(media_duration, media_timescale));
    body.extend_from_slice(&handler_box());
    body.extend_from_slice(&media_information_box(
        sample_entry,
        sizes,
        stts_entries,
        chunk_offset,
        use_co64,
    ));
    box_of(b"mdia", &body)
}

/// The header of the media: how long it runs and what it holds.
fn media_header(duration: u64, timescale: u32) -> Vec<u8> {
    let mut body = Vec::new();
    if duration > u32::MAX as u64 {
        body.extend_from_slice(&0x0100_0000u32.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&0u64.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&duration.to_be_bytes());
    } else {
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&0u32.to_be_bytes());
        body.extend_from_slice(&timescale.to_be_bytes());
        body.extend_from_slice(&(duration as u32).to_be_bytes());
    }
    body.extend_from_slice(&0x55C4u16.to_be_bytes());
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
    body.extend_from_slice(b"SoundHandler\0");
    box_of(b"hdlr", &body)
}

/// The information box: the table of the samples of the sound.
fn media_information_box(
    sample_entry: &[u8],
    sizes: &[u32],
    stts_entries: &[(u32, u32)],
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&sound_header());
    body.extend_from_slice(&data_information_box());
    body.extend_from_slice(&sample_table(
        sample_entry,
        sizes,
        stts_entries,
        chunk_offset,
        use_co64,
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

/// The data information box (`dinf` -> `dref` -> self-contained `url `).
fn data_information_box() -> Vec<u8> {
    let url = box_of(b"url ", &0x0000_0001u32.to_be_bytes());
    let mut dref_body = Vec::with_capacity(8 + url.len());
    dref_body.extend_from_slice(&0u32.to_be_bytes());
    dref_body.extend_from_slice(&1u32.to_be_bytes());
    dref_body.extend_from_slice(&url);
    let dref = box_of(b"dref", &dref_body);
    box_of(b"dinf", &dref)
}

/// The table of the samples of the sound.
fn sample_table(
    sample_entry: &[u8],
    sizes: &[u32],
    stts_entries: &[(u32, u32)],
    chunk_offset: u64,
    use_co64: bool,
) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&sample_description(sample_entry));
    body.extend_from_slice(&time_to_sample(stts_entries));
    body.extend_from_slice(&sample_to_chunk(sizes.len() as u32));
    body.extend_from_slice(&sample_sizes(sizes));
    body.extend_from_slice(&chunk_offsets(chunk_offset, use_co64));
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
fn time_to_sample(entries: &[(u32, u32)]) -> Vec<u8> {
    let mut body = Vec::with_capacity(8 + entries.len() * 8);
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&(entries.len() as u32).to_be_bytes());
    for &(count, delta) in entries {
        body.extend_from_slice(&count.to_be_bytes());
        body.extend_from_slice(&delta.to_be_bytes());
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

/// The box that says where the chunks of sound start (`stco` or `co64`).
fn chunk_offsets(offset: u64, use_co64: bool) -> Vec<u8> {
    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&1u32.to_be_bytes());
    if use_co64 {
        body.extend_from_slice(&offset.to_be_bytes());
        box_of(b"co64", &body)
    } else {
        body.extend_from_slice(&(offset as u32).to_be_bytes());
        box_of(b"stco", &body)
    }
}

/// The 16.16 fixed-point sample rate stored in an ISO BMFF audio sample entry.
fn fixed_point_sample_rate(sample_rate: u32) -> u32 {
    (sample_rate.min(u16::MAX as u32)) << 16
}

/// The sample entry of an AAC track.
fn aac_sample_entry(
    config: &AacConfig,
    max_bitrate_bps: u32,
    avg_bitrate_bps: u32,
) -> R<Vec<u8>> {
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
    body.extend_from_slice(&fixed_point_sample_rate(config.sample_rate).to_be_bytes());
    body.extend_from_slice(&decoder_config(config, max_bitrate_bps, avg_bitrate_bps));
    Ok(sample_entry(b"mp4a", &body))
}

/// The sample entry of an Apple Lossless (ALAC) track.
fn alac_sample_entry(
    sample_rate: u32,
    channels: usize,
    frame_length: u32,
    bit_depth: u8,
    max_frame_bytes: u32,
    avg_bitrate_bps: u32,
) -> Vec<u8> {
    let mut cookie = Vec::with_capacity(28);
    cookie.extend_from_slice(&0u32.to_be_bytes()); // FullBox version + flags
    cookie.extend_from_slice(&frame_length.to_be_bytes());
    cookie.push(0); // compatibleVersion
    cookie.push(bit_depth);
    cookie.push(40); // pb
    cookie.push(10); // mb
    cookie.push(14); // kb
    cookie.push(channels as u8);
    cookie.extend_from_slice(&255u16.to_be_bytes()); // maxRun
    cookie.extend_from_slice(&max_frame_bytes.to_be_bytes());
    cookie.extend_from_slice(&avg_bitrate_bps.to_be_bytes());
    cookie.extend_from_slice(&sample_rate.to_be_bytes());
    let alac_config_box = box_of(b"alac", &cookie);

    let mut body = Vec::with_capacity(28 + alac_config_box.len());
    body.extend_from_slice(&[0u8; 6]);
    body.extend_from_slice(&1u16.to_be_bytes());
    body.extend_from_slice(&[0u8; 8]);
    body.extend_from_slice(&(channels as u16).to_be_bytes());
    body.extend_from_slice(&16u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&0u16.to_be_bytes());
    body.extend_from_slice(&fixed_point_sample_rate(sample_rate).to_be_bytes());
    body.extend_from_slice(&alac_config_box);
    sample_entry(b"alac", &body)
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
    body.extend_from_slice(&fixed_point_sample_rate(buffer.sample_rate()).to_be_bytes());
    Ok(sample_entry(b"sowt", &body))
}

/// The box that describes the codec of an AAC track (`esds`).
fn decoder_config(
    config: &AacConfig,
    max_bitrate_bps: u32,
    avg_bitrate_bps: u32,
) -> Vec<u8> {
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
    decoder.extend_from_slice(&max_bitrate_bps.to_be_bytes());
    decoder.extend_from_slice(&avg_bitrate_bps.to_be_bytes());
    decoder.extend_from_slice(&specific);

    let mut descriptor = Vec::new();
    descriptor.push(0x03);
    descriptor.extend_from_slice(&descriptor_length(3 + decoder.len() + 3));
    descriptor.extend_from_slice(&1u16.to_be_bytes());
    descriptor.push(0x00);
    descriptor.extend_from_slice(&decoder);
    descriptor.extend_from_slice(&[0x06, 0x01, 0x02]);

    let mut body = Vec::new();
    body.extend_from_slice(&0u32.to_be_bytes());
    body.extend_from_slice(&descriptor);
    box_of(b"esds", &body)
}

/// The ISO/IEC 14496-1 big-endian base-128 expandable descriptor length.
fn descriptor_length(length: usize) -> Vec<u8> {
    let mut chunks = Vec::new();
    let mut value = length;
    loop {
        chunks.push((value & 0x7F) as u8);
        value >>= 7;
        if value == 0 {
            break;
        }
    }
    chunks.reverse();
    let last = chunks.len() - 1;
    for byte in &mut chunks[..last] {
        *byte |= 0x80;
    }
    chunks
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

// ---------------------------------------------------------------------------
// Apple Lossless (ALAC) uncompressed-frame packet encoder (1-8ch, 16/24-bit)
// ---------------------------------------------------------------------------

struct MsbBitWriter {
    bytes: Vec<u8>,
    cur: u8,
    bits: u8,
}

impl MsbBitWriter {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            bytes: Vec::with_capacity(capacity),
            cur: 0,
            bits: 0,
        }
    }

    fn write_bits(&mut self, value: u32, count: u8) {
        for shift in (0..count).rev() {
            self.cur = (self.cur << 1) | (((value >> shift) & 1) as u8);
            self.bits += 1;
            if self.bits == 8 {
                self.bytes.push(self.cur);
                self.cur = 0;
                self.bits = 0;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.cur <<= 8 - self.bits;
            self.bytes.push(self.cur);
        }
        self.bytes
    }
}

enum AlacElement {
    Sce { tag: u32, ch: usize },
    Cpe { tag: u32, left: usize, right: usize },
}

fn alac_channel_elements(channels: usize) -> R<Vec<AlacElement>> {
    use AlacElement::{Cpe, Sce};
    Ok(match channels {
        1 => vec![Sce { tag: 0, ch: 0 }],
        2 => vec![Cpe {
            tag: 0,
            left: 0,
            right: 1,
        }],
        3 => vec![
            Sce { tag: 0, ch: 2 },
            Cpe {
                tag: 0,
                left: 0,
                right: 1,
            },
        ],
        4 => vec![
            Sce { tag: 0, ch: 2 },
            Cpe {
                tag: 0,
                left: 0,
                right: 1,
            },
            Sce { tag: 1, ch: 3 },
        ],
        5 => vec![
            Sce { tag: 0, ch: 2 },
            Cpe {
                tag: 0,
                left: 0,
                right: 1,
            },
            Cpe {
                tag: 1,
                left: 3,
                right: 4,
            },
        ],
        6 => vec![
            Sce { tag: 0, ch: 2 },
            Cpe {
                tag: 0,
                left: 0,
                right: 1,
            },
            Cpe {
                tag: 1,
                left: 4,
                right: 5,
            },
            Sce { tag: 1, ch: 3 },
        ],
        7 => vec![
            Sce { tag: 0, ch: 2 },
            Cpe {
                tag: 0,
                left: 0,
                right: 1,
            },
            Cpe {
                tag: 1,
                left: 5,
                right: 6,
            },
            Sce { tag: 1, ch: 4 },
            Sce { tag: 2, ch: 3 },
        ],
        8 => vec![
            Sce { tag: 0, ch: 2 },
            Cpe {
                tag: 0,
                left: 0,
                right: 1,
            },
            Cpe {
                tag: 1,
                left: 6,
                right: 7,
            },
            Cpe {
                tag: 2,
                left: 4,
                right: 5,
            },
            Sce { tag: 1, ch: 3 },
        ],
        _ => return Err(format!("ALAC supports 1 to 8 channels, not {channels}")),
    })
}

fn encode_alac_packets(
    buffer: &AudioBuffer,
    block_frames: u32,
) -> R<(Vec<u8>, Vec<u32>, Vec<(u32, u32)>, u8)> {
    let channels = buffer.channels();
    let elements = alac_channel_elements(channels)?;
    let (bit_depth, samples_i32): (u8, Vec<i32>) = match buffer.format() {
        SampleFormat::Int16 => (16, buffer.to_i16().into_iter().map(i32::from).collect()),
        SampleFormat::Int24 | SampleFormat::Float32 => (24, buffer.to_i24()),
        SampleFormat::Int32 => (32, buffer.to_i32()),
    };
    let mask = match bit_depth {
        32 => 0xFFFF_FFFF,
        24 => 0x00FF_FFFF,
        _ => 0x0000_FFFF,
    };
    let total_frames = buffer.frames() as usize;
    let block = block_frames as usize;
    let packet_count = total_frames.div_ceil(block);

    let mut media = Vec::new();
    let mut sizes = Vec::with_capacity(packet_count);
    let mut stts_entries: Vec<(u32, u32)> = Vec::new();

    let mut start = 0usize;
    while start < total_frames {
        let count = block.min(total_frames - start);
        let has_size = count != block;
        let mut bw = MsbBitWriter::with_capacity(count * channels * (bit_depth as usize / 8) + 16);
        for element in &elements {
            match *element {
                AlacElement::Sce { tag, ch } => {
                    bw.write_bits(0, 3); // ID_SCE
                    bw.write_bits(tag, 4);
                    bw.write_bits(0, 12); // unused
                    bw.write_bits(u32::from(has_size), 1);
                    bw.write_bits(0, 2); // unusedBytes
                    bw.write_bits(1, 1); // isNotCompressed = 1
                    if has_size {
                        bw.write_bits(count as u32, 32);
                    }
                    for i in 0..count {
                        let s = samples_i32[(start + i) * channels + ch];
                        bw.write_bits((s as u32) & mask, bit_depth);
                    }
                }
                AlacElement::Cpe { tag, left, right } => {
                    bw.write_bits(1, 3); // ID_CPE
                    bw.write_bits(tag, 4);
                    bw.write_bits(0, 12); // unused
                    bw.write_bits(u32::from(has_size), 1);
                    bw.write_bits(0, 2); // unusedBytes
                    bw.write_bits(1, 1); // isNotCompressed = 1
                    if has_size {
                        bw.write_bits(count as u32, 32);
                    }
                    for i in 0..count {
                        let base = (start + i) * channels;
                        bw.write_bits((samples_i32[base + left] as u32) & mask, bit_depth);
                        bw.write_bits((samples_i32[base + right] as u32) & mask, bit_depth);
                    }
                }
            }
        }
        bw.write_bits(7, 3); // ID_END
        let packet = bw.finish();
        sizes.push(packet.len() as u32);
        media.extend_from_slice(&packet);
        let delta = count as u32;
        if let Some(last) = stts_entries.last_mut() {
            if last.1 == delta {
                last.0 += 1;
            } else {
                stts_entries.push((1, delta));
            }
        } else {
            stts_entries.push((1, delta));
        }
        start += count;
    }

    Ok((media, sizes, stts_entries, bit_depth))
}

// ---------------------------------------------------------------------------
// RFC 9639 Lossless FLAC and RFC 3533 / RFC 9639 Ogg FLAC encoders
// ---------------------------------------------------------------------------

struct EncodedFlacStream {
    streaminfo: [u8; 34],
    frames: Vec<(Vec<u8>, u32)>,
}

fn encode_flac_stream(buffer: &AudioBuffer) -> R<EncodedFlacStream> {
    if buffer.frames() == 0 {
        return Err("the sound holds no frames to encode as FLAC".to_string());
    }
    let channels = buffer.channels();
    if channels == 0 || channels > 8 {
        return Err(format!("FLAC supports 1 to 8 channels, not {channels}"));
    }
    let sample_rate = buffer.sample_rate();
    if sample_rate == 0 || sample_rate > 655_350 {
        return Err(format!(
            "the sample rate {sample_rate} is outside the FLAC range (1..=655350 Hz)"
        ));
    }
    let (bits_per_sample, pcm): (u16, Vec<i32>) = match buffer.format() {
        SampleFormat::Int16 => (16, buffer.to_i16().into_iter().map(i32::from).collect()),
        SampleFormat::Int24 | SampleFormat::Float32 => (24, buffer.to_i24()),
        SampleFormat::Int32 => (32, buffer.to_i32()),
    };

    // RFC 9639 Section 8.2: MD5 over interleaved little-endian signed PCM bytes.
    let mut md5 = Md5Hasher::new();
    match bits_per_sample {
        32 => {
            for &s in &pcm {
                md5.update(&s.to_le_bytes());
            }
        }
        24 => {
            for &s in &pcm {
                let b = s.to_le_bytes();
                md5.update(&b[0..3]);
            }
        }
        _ => {
            for &s in &pcm {
                md5.update(&(s as i16).to_le_bytes());
            }
        }
    }
    let pcm_md5 = md5.finalize();

    let block_size: usize = 1024;
    let total_frames = buffer.frames() as usize;
    let mut frames = Vec::with_capacity(total_frames.div_ceil(block_size));
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;

    let mut frame_index = 0u64;
    let mut start = 0usize;
    while start < total_frames {
        let count = block_size.min(total_frames - start);
        let chunk = &pcm[start * channels..(start + count) * channels];
        let encoded = encode_flac_frame(
            chunk,
            count,
            channels,
            sample_rate,
            bits_per_sample,
            frame_index,
        );
        let len = encoded.len() as u32;
        min_frame_size = min_frame_size.min(len);
        max_frame_size = max_frame_size.max(len);
        frames.push((encoded, count as u32));
        frame_index += 1;
        start += count;
    }

    let mut streaminfo = [0u8; 34];
    let bs = block_size as u16;
    streaminfo[0..2].copy_from_slice(&bs.to_be_bytes());
    streaminfo[2..4].copy_from_slice(&bs.to_be_bytes());
    let min_fs = min_frame_size.min(0xFF_FFFF);
    let max_fs = max_frame_size.min(0xFF_FFFF);
    streaminfo[4..7].copy_from_slice(&min_fs.to_be_bytes()[1..4]);
    streaminfo[7..10].copy_from_slice(&max_fs.to_be_bytes()[1..4]);

    let total_samples = buffer.frames();
    let sr = sample_rate & 0xF_FFFF;
    let ch_m1 = ((channels - 1) & 0x07) as u32;
    let bps_m1 = ((bits_per_sample - 1) & 0x1F) as u32;
    let hi_total = ((total_samples >> 32) & 0x0F) as u32;
    let packed = (sr << 12) | (ch_m1 << 9) | (bps_m1 << 4) | hi_total;
    streaminfo[10..14].copy_from_slice(&packed.to_be_bytes());
    streaminfo[14..18].copy_from_slice(&(total_samples as u32).to_be_bytes());
    streaminfo[18..34].copy_from_slice(&pcm_md5);

    Ok(EncodedFlacStream { streaminfo, frames })
}

fn encode_flac_frame(
    interleaved: &[i32],
    samples_per_ch: usize,
    channels: usize,
    sample_rate: u32,
    bits_per_sample: u16,
    frame_number: u64,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(32 + interleaved.len() * (bits_per_sample as usize / 8));
    // Sync code 0xFFF8 (fixed blocksize = 0)
    out.push(0xFF);
    out.push(0xF8);

    let (bs_code, bs_ext): (u8, bool) = match samples_per_ch {
        192 => (0x1, false),
        256 => (0x8, false),
        512 => (0x9, false),
        1024 => (0xA, false),
        2048 => (0xB, false),
        4096 => (0xC, false),
        _ => (0x7, true),
    };
    let sr_code: u8 = match sample_rate {
        88_200 => 0x1,
        176_400 => 0x2,
        192_000 => 0x3,
        8_000 => 0x4,
        16_000 => 0x5,
        22_050 => 0x6,
        24_000 => 0x7,
        32_000 => 0x8,
        44_100 => 0x9,
        48_000 => 0xA,
        96_000 => 0xB,
        _ => 0x0, // read exact sample rate from STREAMINFO
    };
    out.push((bs_code << 4) | sr_code);

    let ch_code = ((channels - 1) as u8) & 0x07;
    let bps_code = match bits_per_sample {
        32 => 0b111,
        24 => 0b110,
        16 => 0b100,
        _ => 0b000,
    };
    out.push((ch_code << 4) | (bps_code << 1));

    write_flac_utf8_u64(&mut out, frame_number);
    if bs_ext {
        out.extend_from_slice(&((samples_per_ch - 1) as u16).to_be_bytes());
    }
    let crc8 = flac_crc8(&out);
    out.push(crc8);

    for ch in 0..channels {
        let first = interleaved[ch];
        let is_constant = (1..samples_per_ch).all(|i| interleaved[i * channels + ch] == first);
        if is_constant {
            // CONSTANT subframe: header byte 0x00 (0 | 000000 | 0)
            out.push(0x00);
            match bits_per_sample {
                32 => out.extend_from_slice(&first.to_be_bytes()),
                24 => {
                    let b = first.to_be_bytes();
                    out.extend_from_slice(&[b[1], b[2], b[3]]);
                }
                _ => out.extend_from_slice(&(first as i16).to_be_bytes()),
            }
        } else {
            // VERBATIM subframe: header byte 0x02 (0 | 000001 | 0)
            out.push(0x02);
            match bits_per_sample {
                32 => {
                    for i in 0..samples_per_ch {
                        out.extend_from_slice(&interleaved[i * channels + ch].to_be_bytes());
                    }
                }
                24 => {
                    for i in 0..samples_per_ch {
                        let b = interleaved[i * channels + ch].to_be_bytes();
                        out.extend_from_slice(&[b[1], b[2], b[3]]);
                    }
                }
                _ => {
                    for i in 0..samples_per_ch {
                        out.extend_from_slice(&(interleaved[i * channels + ch] as i16).to_be_bytes());
                    }
                }
            }
        }
    }

    let crc16 = flac_crc16(&out);
    out.extend_from_slice(&crc16.to_be_bytes());
    out
}

fn write_flac_utf8_u64(out: &mut Vec<u8>, v: u64) {
    if v < 0x80 {
        out.push(v as u8);
    } else if v < 0x800 {
        out.push(0xC0 | ((v >> 6) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x1_0000 {
        out.push(0xE0 | ((v >> 12) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x20_0000 {
        out.push(0xF0 | ((v >> 18) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else if v < 0x400_0000 {
        out.push(0xF8 | ((v >> 24) as u8));
        out.push(0x80 | (((v >> 18) & 0x3F) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    } else {
        out.push(0xFC | (((v >> 30) & 0x01) as u8));
        out.push(0x80 | (((v >> 24) & 0x3F) as u8));
        out.push(0x80 | (((v >> 18) & 0x3F) as u8));
        out.push(0x80 | (((v >> 12) & 0x3F) as u8));
        out.push(0x80 | (((v >> 6) & 0x3F) as u8));
        out.push(0x80 | ((v & 0x3F) as u8));
    }
}

fn flac_crc8(data: &[u8]) -> u8 {
    let mut crc = 0u8;
    for &byte in data {
        crc ^= byte;
        for _ in 0..8 {
            crc = if (crc & 0x80) != 0 {
                (crc << 1) ^ 0x07
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn flac_crc16(data: &[u8]) -> u16 {
    let mut crc = 0u16;
    for &byte in data {
        crc ^= u16::from(byte) << 8;
        for _ in 0..8 {
            crc = if (crc & 0x8000) != 0 {
                (crc << 1) ^ 0x8005
            } else {
                crc << 1
            };
        }
    }
    crc
}

/// Stream an `AudioBuffer` directly into a RIFF WAVE writer in bounded R16
/// I/O chunks without materializing a full encoded output buffer in memory.
///
/// - `SampleFormat::Int32` is written losslessly as 32-bit signed integer PCM
///   (`pcm_s32le`, preserving all 32 integer bits with zero `f32` conversion).
/// - All other formats are written as 32-bit IEEE float PCM (`pcm_f32le`).
///
/// Returns `(codec_label, bytes_written)`.
pub fn write_wav_to_writer<W: Write>(
    writer: &mut W,
    buffer: &AudioBuffer,
) -> R<(&'static str, u64)> {
    if buffer.frames() == 0 {
        return Err("the sound holds no frames to encode as WAVE".to_string());
    }
    let channels = buffer.channels();
    let sample_rate = buffer.sample_rate();
    let stride = 4usize;
    let block_align = channels
        .checked_mul(stride)
        .and_then(|bytes| u16::try_from(bytes).ok())
        .filter(|bytes| *bytes != 0)
        .ok_or_else(|| "Invalid Wave block alignment".to_string())?;
    let byte_rate = sample_rate
        .checked_mul(u32::from(block_align))
        .filter(|rate| *rate != 0)
        .ok_or_else(|| "Invalid Wave byte rate".to_string())?;
    let is_int32 = buffer.format() == SampleFormat::Int32;
    let extended = channels > 2;
    let inner_code: u16 = if is_int32 { 1 } else { 3 };
    let code: u16 = if extended && is_int32 { 0xFFFE } else { inner_code };
    let format_len: usize = if extended { 40 } else { 18 };
    let total_samples = buffer.samples().len();
    let body_len = total_samples
        .checked_mul(stride)
        .filter(|len| *len <= u32::MAX as usize - (20 + format_len))
        .ok_or_else(|| "Wave data exceeds the RIFF size limit".to_string())?;

    let mut header = Vec::with_capacity(28 + format_len);
    header.extend_from_slice(b"RIFF");
    header.extend_from_slice(&((4 + 8 + format_len + 8 + body_len) as u32).to_le_bytes());
    header.extend_from_slice(b"WAVE");
    header.extend_from_slice(b"fmt ");
    header.extend_from_slice(&(format_len as u32).to_le_bytes());
    header.extend_from_slice(&code.to_le_bytes());
    header.extend_from_slice(&(channels as u16).to_le_bytes());
    header.extend_from_slice(&sample_rate.to_le_bytes());
    header.extend_from_slice(&byte_rate.to_le_bytes());
    header.extend_from_slice(&block_align.to_le_bytes());
    header.extend_from_slice(&32u16.to_le_bytes());
    if extended {
        let mask: u32 = match channels {
            1 => 0x4,
            2 => 0x3,
            3 => 0x7,
            4 => 0x33,
            5 => 0x37,
            6 => 0x3F,
            7 => 0x70F,
            8 => 0x63F,
            _ => 0,
        };
        header.extend_from_slice(&22u16.to_le_bytes());
        header.extend_from_slice(&32u16.to_le_bytes());
        header.extend_from_slice(&mask.to_le_bytes());
        let mut subformat = [0u8; 16];
        subformat[0..2].copy_from_slice(&inner_code.to_le_bytes());
        subformat[6] = 0x10;
        subformat[8] = 0x80;
        subformat[10] = 0xAA;
        subformat[12] = 0x38;
        subformat[13] = 0x9B;
        subformat[14] = 0x71;
        header.extend_from_slice(&subformat);
    } else {
        header.extend_from_slice(&0u16.to_le_bytes());
    }
    header.extend_from_slice(b"data");
    header.extend_from_slice(&(body_len as u32).to_le_bytes());
    writer
        .write_all(&header)
        .map_err(|e| format!("failed to write WAVE header: {e}"))?;

    let policy = disc_library::memory_budget::shared_policy();
    let chunk_bytes = disc_library::memory_budget::delivery_chunk_bytes(&policy, 256 * 1024);
    let samples_per_chunk = (chunk_bytes / 4).max(4096);
    let mut chunk_buf = Vec::new();
    chunk_buf
        .try_reserve_exact(samples_per_chunk * 4)
        .map_err(|_| "WAVE streaming chunk allocation failed".to_string())?;

    let samples = buffer.samples();
    let scale = buffer.format().full_scale_units();
    let mut pos = 0usize;
    while pos < samples.len() {
        let end = (pos + samples_per_chunk).min(samples.len());
        chunk_buf.clear();
        if is_int32 {
            for &value in &samples[pos..end] {
                let rounded = value.round();
                let s = if rounded <= -2147483648.0 {
                    i32::MIN
                } else if rounded >= 2147483647.0 {
                    i32::MAX
                } else {
                    rounded as i32
                };
                chunk_buf.extend_from_slice(&s.to_le_bytes());
            }
        } else {
            for &value in &samples[pos..end] {
                let clamped = ((value / scale) as f32).clamp(-1.0, 1.0);
                chunk_buf.extend_from_slice(&clamped.to_le_bytes());
            }
        }
        writer
            .write_all(&chunk_buf)
            .map_err(|e| format!("failed to write WAVE audio chunk: {e}"))?;
        pos = end;
    }

    let codec = if is_int32 { "pcm-int32" } else { "pcm-float32" };
    Ok((codec, (header.len() + body_len) as u64))
}

fn convert_chunk_to_flac_pcm(
    buffer: &AudioBuffer,
    bits_per_sample: u16,
    start_frame: usize,
    count_frames: usize,
    out: &mut Vec<i32>,
) {
    let channels = buffer.channels();
    let samples = buffer.samples();
    let start_idx = start_frame * channels;
    let end_idx = (start_frame + count_frames) * channels;
    let slice = &samples[start_idx..end_idx];
    out.clear();
    let scale = buffer.format().full_scale_units();
    match (buffer.format(), bits_per_sample) {
        (SampleFormat::Int16, 16) => {
            for &v in slice {
                out.push(v.round().clamp(-32768.0, 32767.0) as i32);
            }
        }
        (SampleFormat::Int24, 24) => {
            for &v in slice {
                out.push(v.round().clamp(-8388608.0, 8388607.0) as i32);
            }
        }
        (SampleFormat::Int32, 32) => {
            for &v in slice {
                let r = v.round();
                let s = if r <= -2147483648.0 {
                    i32::MIN
                } else if r >= 2147483647.0 {
                    i32::MAX
                } else {
                    r as i32
                };
                out.push(s);
            }
        }
        (_, 32) => {
            for &v in slice {
                out.push(quantize(v / scale, 2147483648.0, 2147483647.0) as i32);
            }
        }
        (_, 24) => {
            for &v in slice {
                out.push(quantize(v / scale, 8388608.0, 8388607.0) as i32);
            }
        }
        _ => {
            for &v in slice {
                out.push(quantize(v / scale, 32768.0, 32767.0) as i32);
            }
        }
    }
}

fn build_flac_streaminfo_bytes(
    block_size: u16,
    min_frame_size: u32,
    max_frame_size: u32,
    sample_rate: u32,
    channels: usize,
    bits_per_sample: u16,
    total_samples: u64,
    pcm_md5: &[u8; 16],
) -> [u8; 34] {
    let mut streaminfo = [0u8; 34];
    streaminfo[0..2].copy_from_slice(&block_size.to_be_bytes());
    streaminfo[2..4].copy_from_slice(&block_size.to_be_bytes());
    let min_fs = min_frame_size.min(0xFF_FFFF);
    let max_fs = max_frame_size.min(0xFF_FFFF);
    streaminfo[4..7].copy_from_slice(&min_fs.to_be_bytes()[1..4]);
    streaminfo[7..10].copy_from_slice(&max_fs.to_be_bytes()[1..4]);
    let sr = sample_rate & 0xF_FFFF;
    let ch_m1 = ((channels - 1) & 0x07) as u32;
    let bps_m1 = ((bits_per_sample - 1) & 0x1F) as u32;
    let hi_total = ((total_samples >> 32) & 0x0F) as u32;
    let packed = (sr << 12) | (ch_m1 << 9) | (bps_m1 << 4) | hi_total;
    streaminfo[10..14].copy_from_slice(&packed.to_be_bytes());
    streaminfo[14..18].copy_from_slice(&(total_samples as u32).to_be_bytes());
    streaminfo[18..34].copy_from_slice(pcm_md5);
    streaminfo
}

fn update_flac_md5(md5: &mut Md5Hasher, pcm: &[i32], bits_per_sample: u16) {
    match bits_per_sample {
        32 => {
            for &s in pcm {
                md5.update(&s.to_le_bytes());
            }
        }
        24 => {
            for &s in pcm {
                let b = s.to_le_bytes();
                md5.update(&b[0..3]);
            }
        }
        _ => {
            for &s in pcm {
                md5.update(&(s as i16).to_le_bytes());
            }
        }
    }
}

/// Stream a standalone RFC 9639 `.flac` file directly into `writer` one
/// 1024-frame block at a time, patching `STREAMINFO` (min/max frame size and
/// PCM MD5) in place at completion so no full-file output buffer is materialized.
pub fn write_flac_to_writer<W: Write + Seek>(writer: &mut W, buffer: &AudioBuffer) -> R<u64> {
    if buffer.frames() == 0 {
        return Err("the sound holds no frames to encode as FLAC".to_string());
    }
    let channels = buffer.channels();
    if channels == 0 || channels > 8 {
        return Err(format!("FLAC supports 1 to 8 channels, not {channels}"));
    }
    let sample_rate = buffer.sample_rate();
    if sample_rate == 0 || sample_rate > 655_350 {
        return Err(format!(
            "the sample rate {sample_rate} is outside the FLAC range (1..=655350 Hz)"
        ));
    }
    let bits_per_sample: u16 = match buffer.format() {
        SampleFormat::Int16 => 16,
        SampleFormat::Int24 | SampleFormat::Float32 => 24,
        SampleFormat::Int32 => 32,
    };

    let base_pos = writer
        .stream_position()
        .map_err(|e| format!("failed to query FLAC writer offset: {e}"))?;
    writer
        .write_all(b"fLaC")
        .and_then(|()| writer.write_all(&[0x80, 0x00, 0x00, 34]))
        .and_then(|()| writer.write_all(&[0u8; 34]))
        .map_err(|e| format!("failed to write FLAC header: {e}"))?;

    let block_size: usize = 1024;
    let total_frames = buffer.frames() as usize;
    let mut md5 = Md5Hasher::new();
    let mut pcm_chunk = Vec::with_capacity(block_size * channels);
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;
    let mut bytes_written = 42u64;

    let mut frame_index = 0u64;
    let mut start = 0usize;
    while start < total_frames {
        let count = block_size.min(total_frames - start);
        convert_chunk_to_flac_pcm(buffer, bits_per_sample, start, count, &mut pcm_chunk);
        update_flac_md5(&mut md5, &pcm_chunk, bits_per_sample);
        let encoded = encode_flac_frame(
            &pcm_chunk,
            count,
            channels,
            sample_rate,
            bits_per_sample,
            frame_index,
        );
        let len = encoded.len() as u32;
        min_frame_size = min_frame_size.min(len);
        max_frame_size = max_frame_size.max(len);
        writer
            .write_all(&encoded)
            .map_err(|e| format!("failed to write FLAC frame: {e}"))?;
        bytes_written += encoded.len() as u64;
        frame_index += 1;
        start += count;
    }

    let pcm_md5 = md5.finalize();
    let streaminfo = build_flac_streaminfo_bytes(
        block_size as u16,
        min_frame_size,
        max_frame_size,
        sample_rate,
        channels,
        bits_per_sample,
        buffer.frames(),
        &pcm_md5,
    );
    writer
        .seek(SeekFrom::Start(base_pos + 8))
        .and_then(|_| writer.write_all(&streaminfo))
        .and_then(|_| writer.seek(SeekFrom::Start(base_pos + bytes_written)))
        .map_err(|e| format!("failed to finalize FLAC STREAMINFO: {e}"))?;
    Ok(bytes_written)
}

/// Build a standalone RFC 9639 `.flac` file from a sound buffer.
pub fn build_flac(buffer: &AudioBuffer) -> R<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    write_flac_to_writer(&mut cursor, buffer)?;
    Ok(cursor.into_inner())
}

/// Write a standalone RFC 9639 `.flac` file from a sound buffer.
pub fn write_flac(path: &Path, buffer: &AudioBuffer) -> R<()> {
    let file = std::fs::File::create(path)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    write_flac_to_writer(&mut writer, buffer)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))?;
    writer
        .flush()
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))
}

/// RFC 3533 Ogg CRC-32 (polynomial 0x04C11DB7, MSB-first, unreflected).
fn ogg_crc32(data: &[u8]) -> u32 {
    let mut crc = 0u32;
    for &byte in data {
        crc ^= u32::from(byte) << 24;
        for _ in 0..8 {
            crc = if (crc & 0x8000_0000) != 0 {
                (crc << 1) ^ 0x04C1_1DB7
            } else {
                crc << 1
            };
        }
    }
    crc
}

fn append_ogg_packet_pages(
    out: &mut Vec<u8>,
    packet: &[u8],
    serial: u32,
    sequence: &mut u32,
    granule: u64,
    bos: bool,
    eos: bool,
) {
    // Build the Ogg lacing table for this packet: full 255-byte segments plus a
    // final segment in 0..255 terminating the packet.
    let full_segments = packet.len() / 255;
    let rem = (packet.len() % 255) as u8;
    let mut lacing = Vec::with_capacity(full_segments + 1);
    lacing.resize(full_segments, 255u8);
    lacing.push(rem);

    let mut seg_pos = 0usize;
    let mut byte_pos = 0usize;
    let mut first_page = true;

    while seg_pos < lacing.len() {
        let take = (lacing.len() - seg_pos).min(255);
        let seg_slice = &lacing[seg_pos..seg_pos + take];
        let payload_len: usize = seg_slice.iter().map(|&n| usize::from(n)).sum();
        let last_page = seg_pos + take == lacing.len();

        let mut header_type = 0u8;
        if !first_page {
            header_type |= 0x01; // continued packet
        }
        if bos && first_page {
            header_type |= 0x02;
        }
        if eos && last_page {
            header_type |= 0x04;
        }
        let page_granule = if last_page { granule } else { u64::MAX };

        let page_start = out.len();
        out.extend_from_slice(b"OggS");
        out.push(0); // stream_structure_version
        out.push(header_type);
        out.extend_from_slice(&page_granule.to_le_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
        out.extend_from_slice(&sequence.to_le_bytes());
        out.extend_from_slice(&0u32.to_be_bytes()); // CRC placeholder
        out.push(take as u8);
        out.extend_from_slice(seg_slice);
        out.extend_from_slice(&packet[byte_pos..byte_pos + payload_len]);

        let crc = ogg_crc32(&out[page_start..]);
        out[page_start + 22..page_start + 26].copy_from_slice(&crc.to_le_bytes());

        *sequence += 1;
        seg_pos += take;
        byte_pos += payload_len;
        first_page = false;
    }
}

fn build_ogg_flac_bos_page(serial: u32, streaminfo: &[u8; 34]) -> Vec<u8> {
    let mut id_header = Vec::with_capacity(51);
    id_header.push(0x7F);
    id_header.extend_from_slice(b"FLAC");
    id_header.push(1); // mapping major
    id_header.push(0); // mapping minor
    id_header.extend_from_slice(&1u16.to_be_bytes()); // 1 metadata header packet follows
    id_header.extend_from_slice(b"fLaC");
    id_header.extend_from_slice(&[0x00, 0x00, 0x00, 34]); // STREAMINFO (not last)
    id_header.extend_from_slice(streaminfo);
    let mut page = Vec::with_capacity(79);
    let mut seq = 0u32;
    append_ogg_packet_pages(&mut page, &id_header, serial, &mut seq, 0, true, false);
    page
}

/// Stream an RFC 3533 Ogg container carrying an RFC 9639 Ogg FLAC audio stream
/// directly into `writer` one 1024-frame FLAC block at a time, patching the
/// BOS Page 0 `STREAMINFO` and Ogg CRC-32 in place at completion.
pub fn write_ogg_flac_to_writer<W: Write + Seek>(
    writer: &mut W,
    buffer: &AudioBuffer,
) -> R<u64> {
    if buffer.frames() == 0 {
        return Err("the sound holds no frames to encode as FLAC".to_string());
    }
    let channels = buffer.channels();
    if channels == 0 || channels > 8 {
        return Err(format!("FLAC supports 1 to 8 channels, not {channels}"));
    }
    let sample_rate = buffer.sample_rate();
    if sample_rate == 0 || sample_rate > 655_350 {
        return Err(format!(
            "the sample rate {sample_rate} is outside the FLAC range (1..=655350 Hz)"
        ));
    }
    let bits_per_sample: u16 = match buffer.format() {
        SampleFormat::Int16 => 16,
        SampleFormat::Int24 | SampleFormat::Float32 => 24,
        SampleFormat::Int32 => 32,
    };

    let serial: u32 = 0x464C_4143
        ^ sample_rate.wrapping_mul(0x9E37_79B1)
        ^ (channels as u32).wrapping_mul(0x85EB_CA6B);
    let serial = if serial == 0 { 1 } else { serial };

    let base_pos = writer
        .stream_position()
        .map_err(|e| format!("failed to query Ogg FLAC writer offset: {e}"))?;

    // Placeholder BOS Page 0 (always exactly 79 bytes).
    let placeholder_bos = build_ogg_flac_bos_page(serial, &[0u8; 34]);
    writer
        .write_all(&placeholder_bos)
        .map_err(|e| format!("failed to write Ogg FLAC BOS page: {e}"))?;
    let mut bytes_written = placeholder_bos.len() as u64;

    // Page 1: minimal empty VORBIS_COMMENT metadata block (is_last = 1, zero vendor string).
    let mut seq = 1u32;
    let mut page_buf = Vec::new();
    let comment: [u8; 12] = [0x84, 0x00, 0x00, 0x08, 0, 0, 0, 0, 0, 0, 0, 0];
    append_ogg_packet_pages(&mut page_buf, &comment, serial, &mut seq, 0, false, false);
    writer
        .write_all(&page_buf)
        .map_err(|e| format!("failed to write Ogg FLAC comment page: {e}"))?;
    bytes_written += page_buf.len() as u64;

    let block_size: usize = 1024;
    let total_frames = buffer.frames() as usize;
    let mut md5 = Md5Hasher::new();
    let mut pcm_chunk = Vec::with_capacity(block_size * channels);
    let mut min_frame_size = u32::MAX;
    let mut max_frame_size = 0u32;
    let mut granule = 0u64;
    let mut frame_index = 0u64;
    let mut start = 0usize;

    while start < total_frames {
        let count = block_size.min(total_frames - start);
        convert_chunk_to_flac_pcm(buffer, bits_per_sample, start, count, &mut pcm_chunk);
        update_flac_md5(&mut md5, &pcm_chunk, bits_per_sample);
        let encoded = encode_flac_frame(
            &pcm_chunk,
            count,
            channels,
            sample_rate,
            bits_per_sample,
            frame_index,
        );
        let len = encoded.len() as u32;
        min_frame_size = min_frame_size.min(len);
        max_frame_size = max_frame_size.max(len);
        granule += count as u64;
        let is_last = start + count >= total_frames;
        page_buf.clear();
        append_ogg_packet_pages(&mut page_buf, &encoded, serial, &mut seq, granule, false, is_last);
        writer
            .write_all(&page_buf)
            .map_err(|e| format!("failed to write Ogg FLAC audio page: {e}"))?;
        bytes_written += page_buf.len() as u64;
        frame_index += 1;
        start += count;
    }

    let pcm_md5 = md5.finalize();
    let streaminfo = build_flac_streaminfo_bytes(
        block_size as u16,
        min_frame_size,
        max_frame_size,
        sample_rate,
        channels,
        bits_per_sample,
        buffer.frames(),
        &pcm_md5,
    );
    let final_bos = build_ogg_flac_bos_page(serial, &streaminfo);
    debug_assert_eq!(final_bos.len(), placeholder_bos.len());
    writer
        .seek(SeekFrom::Start(base_pos))
        .and_then(|_| writer.write_all(&final_bos))
        .and_then(|_| writer.seek(SeekFrom::Start(base_pos + bytes_written)))
        .map_err(|e| format!("failed to finalize Ogg FLAC BOS STREAMINFO: {e}"))?;
    Ok(bytes_written)
}

/// Build an RFC 3533 Ogg container carrying an RFC 9639 Ogg FLAC audio stream.
pub fn build_ogg_flac(buffer: &AudioBuffer) -> R<Vec<u8>> {
    let mut cursor = std::io::Cursor::new(Vec::new());
    write_ogg_flac_to_writer(&mut cursor, buffer)?;
    Ok(cursor.into_inner())
}

/// Write an RFC 3533 Ogg FLAC `.ogg` file from a sound buffer.
pub fn write_ogg_flac(path: &Path, buffer: &AudioBuffer) -> R<()> {
    let file = std::fs::File::create(path)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))?;
    let mut writer = std::io::BufWriter::new(file);
    write_ogg_flac_to_writer(&mut writer, buffer)
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))?;
    writer
        .flush()
        .map_err(|error| format!("the file {} could not be written: {error}", path.display()))
}

// ---------------------------------------------------------------------------
// RFC 1321 MD5 for FLAC STREAMINFO PCM integrity digest
// ---------------------------------------------------------------------------

pub(super) struct Md5Hasher {
    state: [u32; 4],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Md5Hasher {
    pub(super) fn new() -> Self {
        Self {
            state: [0x6745_2301, 0xEFCD_AB89, 0x98BA_DCFE, 0x1032_5476],
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub(super) fn update(&mut self, mut input: &[u8]) {
        self.total_bytes += input.len() as u64;
        if self.buf_len > 0 {
            let need = 64 - self.buf_len;
            if input.len() < need {
                self.buf[self.buf_len..self.buf_len + input.len()].copy_from_slice(input);
                self.buf_len += input.len();
                return;
            }
            self.buf[self.buf_len..64].copy_from_slice(&input[..need]);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
            input = &input[need..];
        }
        while input.len() >= 64 {
            let mut block = [0u8; 64];
            block.copy_from_slice(&input[..64]);
            self.compress(&block);
            input = &input[64..];
        }
        if !input.is_empty() {
            self.buf[..input.len()].copy_from_slice(input);
            self.buf_len = input.len();
        }
    }

    pub(super) fn finalize(mut self) -> [u8; 16] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.update(&[0x80]);
        let pad_len = if self.buf_len <= 56 {
            56 - self.buf_len
        } else {
            120 - self.buf_len
        };
        let zeros = [0u8; 64];
        let mut rem = pad_len;
        while rem > 0 {
            let chunk = rem.min(64);
            self.update(&zeros[..chunk]);
            rem -= chunk;
        }
        self.update(&bit_len.to_le_bytes());

        let mut out = [0u8; 16];
        for (i, word) in self.state.iter().enumerate() {
            out[i * 4..(i + 1) * 4].copy_from_slice(&word.to_le_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        const S: [u32; 64] = [
            7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22, 7, 12, 17, 22,
            5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20, 5,  9, 14, 20,
            4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23, 4, 11, 16, 23,
            6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21, 6, 10, 15, 21,
        ];
        const K: [u32; 64] = [
            0xd76aa478, 0xe8c7b756, 0x242070db, 0xc1bdceee,
            0xf57c0faf, 0x4787c62a, 0xa8304613, 0xfd469501,
            0x698098d8, 0x8b44f7af, 0xffff5bb1, 0x895cd7be,
            0x6b901122, 0xfd987193, 0xa679438e, 0x49b40821,
            0xf61e2562, 0xc040b340, 0x265e5a51, 0xe9b6c7aa,
            0xd62f105d, 0x02441453, 0xd8a1e681, 0xe7d3fbc8,
            0x21e1cde6, 0xc33707d6, 0xf4d50d87, 0x455a14ed,
            0xa9e3e905, 0xfcefa3f8, 0x676f02d9, 0x8d2a4c8a,
            0xfffa3942, 0x8771f681, 0x6d9d6122, 0xfde5380c,
            0xa4beea44, 0x4bdecfa9, 0xf6bb4b60, 0xbebfbc70,
            0x289b7ec6, 0xeaa127fa, 0xd4ef3085, 0x04881d05,
            0xd9d4d039, 0xe6db99e5, 0x1fa27cf8, 0xc4ac5665,
            0xf4292244, 0x432aff97, 0xab9423a7, 0xfc93a039,
            0x655b59c3, 0x8f0ccc92, 0xffeff47d, 0x85845dd1,
            0x6fa87e4f, 0xfe2ce6e0, 0xa3014314, 0x4e0811a1,
            0xf7537e82, 0xbd3af235, 0x2ad7d2bb, 0xeb86d391,
        ];
        let mut m = [0u32; 16];
        for (i, word) in m.iter_mut().enumerate() {
            *word = u32::from_le_bytes([
                block[i * 4],
                block[i * 4 + 1],
                block[i * 4 + 2],
                block[i * 4 + 3],
            ]);
        }
        let [mut a, mut b, mut c, mut d] = self.state;
        for i in 0..64 {
            let (f, g) = match i {
                0..=15 => ((b & c) | ((!b) & d), i),
                16..=31 => ((d & b) | ((!d) & c), (5 * i + 1) % 16),
                32..=47 => (b ^ c ^ d, (3 * i + 5) % 16),
                _ => (c ^ (b | (!d)), (7 * i) % 16),
            };
            let temp = d;
            d = c;
            c = b;
            let sum = a.wrapping_add(f).wrapping_add(K[i]).wrapping_add(m[g]);
            b = b.wrapping_add(sum.rotate_left(S[i]));
            a = temp;
        }
        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
    }
}
