// SPDX-License-Identifier: LicenseRef-MITNC-1.0
//! Native audio input capture.
//!
//! The module enumerates the input devices the desktop audio runtime offers,
//! opens the chosen device at the requested format, applies the input gain
//! and keeps every block on the capture clock, so the captured audio stays in
//! step with the video it is recorded with. A machine without an input device
//! reports that as a scoped failure: the other sources of a session keep
//! running and the capture alone is refused.

use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::{Duration, Instant};

use disc_library::memory_budget::BudgetLease;
use disc_os_ffi::audio_input::{
    decode_samples_f64, encode_samples_f64, f64_to_i16_samples, InputStream,
};
use serde_json::{json, Value};

#[allow(unused_imports)]
pub use disc_os_ffi::audio_input::{AlsaCapabilities, InputBackend, InputDevice, SampleFormat};

pub type R<T> = Result<T, String>;

/// The rate the studio mixes, records and monitors in.
pub const PIPELINE_RATE: u32 = 48_000;

/// Default initial stall timeout in milliseconds when not overridden (`0` disables).
pub const DEFAULT_STALL_TIMEOUT_MS: u64 = 5_000;

/// Default mid-stream stall timeout in milliseconds when not overridden (`0` disables).
pub const DEFAULT_MID_STREAM_STALL_TIMEOUT_MS: u64 = 5_000;

/// Runtime-configurable initial and mid-stream stall timeouts for audio input capture.
///
/// `None` disables the corresponding stall timeout (`0` ms in CLI/RPC/UI/settings).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StallTimeouts {
    /// Maximum wait for the first audio block before refusing the capture.
    pub initial: Option<Duration>,
    /// Maximum wait between subsequent audio blocks after audio begins flowing.
    pub mid_stream: Option<Duration>,
}

impl StallTimeouts {
    /// Build stall timeouts from millisecond values without clamping; `0` disables.
    pub const fn from_ms(initial_ms: u64, mid_stream_ms: u64) -> Self {
        Self {
            initial: if initial_ms == 0 {
                None
            } else {
                Some(Duration::from_millis(initial_ms))
            },
            mid_stream: if mid_stream_ms == 0 {
                None
            } else {
                Some(Duration::from_millis(mid_stream_ms))
            },
        }
    }
}

impl Default for StallTimeouts {
    fn default() -> Self {
        Self::from_ms(
            DEFAULT_STALL_TIMEOUT_MS,
            DEFAULT_MID_STREAM_STALL_TIMEOUT_MS,
        )
    }
}

/// The failure a capture reports.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CaptureError {
    /// No input device is present on this machine.
    NoInputDevice,
    /// The named device is not one this machine offers.
    UnknownDevice(String),
    /// The device is present but could not be opened.
    DeviceUnavailable(String),
    /// A setting is not usable.
    InvalidSetting(String),
}

impl std::fmt::Display for CaptureError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NoInputDevice => {
                write!(f, "No audio input device is present on this machine")
            }
            Self::UnknownDevice(name) => {
                write!(
                    f,
                    "The audio input device '{name}' is not available on this machine"
                )
            }
            Self::DeviceUnavailable(reason) => {
                write!(f, "The audio input device could not be opened: {reason}")
            }
            Self::InvalidSetting(reason) => write!(f, "{reason}"),
        }
    }
}

impl std::error::Error for CaptureError {}

/// The runtime settings of one capture.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureConfig {
    /// The device the capture opens. An empty name (or `"default"`) opens the host default device.
    pub device: String,
    /// The sample rate the capture asks the device for.
    pub sample_rate: u32,
    /// The channel count the capture asks the device for.
    pub channels: u16,
    /// The PCM sample encoding requested for the capture and output file.
    pub sample_format: SampleFormat,
    /// The input gain in decibels applied to the captured samples.
    pub gain_db: f64,
    /// Maximum wait in milliseconds for the first audio block (`0` disables).
    pub stall_timeout_ms: u64,
    /// Maximum wait in milliseconds between subsequent audio blocks (`0` disables).
    pub mid_stream_stall_timeout_ms: u64,
}

impl CaptureConfig {
    /// Resolve the configured initial and mid-stream stall timeouts with zero clamping.
    pub const fn stall_timeouts(&self) -> StallTimeouts {
        StallTimeouts::from_ms(self.stall_timeout_ms, self.mid_stream_stall_timeout_ms)
    }
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            device: String::new(),
            sample_rate: PIPELINE_RATE,
            channels: 2,
            sample_format: SampleFormat::S16Le,
            gain_db: 0.0,
            stall_timeout_ms: DEFAULT_STALL_TIMEOUT_MS,
            mid_stream_stall_timeout_ms: DEFAULT_MID_STREAM_STALL_TIMEOUT_MS,
        }
    }
}

/// One block of captured audio as 16-bit PCM.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureBlock {
    /// The position of the block on the capture clock, in milliseconds.
    pub pts_ms: u64,
    /// The rate the samples carry.
    pub sample_rate: u32,
    /// The channel count of the interleaved samples.
    pub channels: u16,
    /// The interleaved samples.
    pub samples: Vec<i16>,
}

/// One block of captured audio at full lossless normalized `f64` precision.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureBlockF64 {
    /// The position of the block on the capture clock, in milliseconds.
    pub pts_ms: u64,
    /// The rate the samples carry.
    pub sample_rate: u32,
    /// The channel count of the interleaved samples.
    pub channels: u16,
    /// The requested output sample format.
    pub sample_format: SampleFormat,
    /// Interleaved normalized samples in `[-1.0, 1.0)`.
    pub samples: Vec<f64>,
}

/// The input devices this machine offers.
pub fn list_devices() -> Vec<InputDevice> {
    disc_os_ffi::audio_input::list_input_devices()
}

/// The device a capture opens when the caller names none.
pub fn default_device(devices: &[InputDevice]) -> Option<&InputDevice> {
    devices
        .iter()
        .find(|device| device.is_default)
        .or_else(|| devices.first())
}

/// The device a capture opens, chosen from the devices the host offers.
///
/// An empty list means the machine has no input device at all, which is a
/// scoped failure of the capture alone. An empty name or `"default"` selects
/// the host's default input device. A specific name the host does not offer is
/// refused the same way, so one bad request never opens another device.
pub fn resolve_device(devices: &[InputDevice], requested: &str) -> Result<String, CaptureError> {
    if devices.is_empty() {
        return Err(CaptureError::NoInputDevice);
    }
    let requested = requested.trim();
    if requested.is_empty() {
        return default_device(devices)
            .map(|device| device.id.clone())
            .ok_or(CaptureError::NoInputDevice);
    }
    if devices.iter().any(|device| device.id == requested) {
        return Ok(requested.to_owned());
    }
    if requested.eq_ignore_ascii_case("default") {
        return default_device(devices)
            .map(|device| device.id.clone())
            .ok_or(CaptureError::NoInputDevice);
    }
    Err(CaptureError::UnknownDevice(requested.to_owned()))
}

/// A live capture from one input device.
pub struct Capture {
    stream: InputStream,
    config: CaptureConfig,
    /// The number of frames handed out so far.
    frames: u64,
    /// The lossless rate conversion that keeps the capture on the target rate.
    resampler: Option<ResamplerF64>,
}

impl Capture {
    /// Open the capture on the chosen device.
    ///
    /// An empty device name (or `"default"`) opens the default device of the
    /// host runtime. A machine without an input device reports
    /// [`CaptureError::NoInputDevice`] and no other source of a session is
    /// affected.
    pub fn open(config: CaptureConfig) -> Result<Self, CaptureError> {
        if config.sample_rate == 0 {
            return Err(CaptureError::InvalidSetting(
                "The audio input sample rate must be at least 1 Hz".into(),
            ));
        }
        if config.channels == 0 {
            return Err(CaptureError::InvalidSetting(
                "The audio input channel count must be at least one".into(),
            ));
        }
        if !config.gain_db.is_finite() {
            return Err(CaptureError::InvalidSetting(
                "The audio input gain must be a finite number of decibels".into(),
            ));
        }
        let requested = config.device.trim();
        let devices = list_devices();
        let device = resolve_device(&devices, requested)?;
        let use_host_default = requested.is_empty() || requested.eq_ignore_ascii_case("default");
        let stream = if use_host_default {
            // Try opening the resolved default endpoint directly; if the host
            // runtime prefers opening its default endpoint handle directly,
            // fall back cleanly to `""`.
            InputStream::open_with_format(
                &device,
                config.sample_rate,
                config.channels,
                config.sample_format,
            )
            .or_else(|_| {
                InputStream::open_with_format(
                    "",
                    config.sample_rate,
                    config.channels,
                    config.sample_format,
                )
            })
            .map_err(CaptureError::DeviceUnavailable)?
        } else {
            InputStream::open_with_format(
                &device,
                config.sample_rate,
                config.channels,
                config.sample_format,
            )
            .map_err(CaptureError::DeviceUnavailable)?
        };
        let device_rate = stream.sample_rate();
        let target_channels = usize::from(config.channels.max(1));
        let resampler = if device_rate > 0 && device_rate != config.sample_rate {
            Some(ResamplerF64::new(
                device_rate,
                config.sample_rate,
                target_channels,
            ))
        } else {
            None
        };
        Ok(Self {
            stream,
            config,
            frames: 0,
            resampler,
        })
    }

    /// The device the capture opened.
    pub fn device_label(&self) -> &str {
        self.stream.device_label()
    }

    /// The backend the capture opened the device on.
    pub fn backend(&self) -> InputBackend {
        self.stream.backend()
    }

    /// The rate the captured blocks carry.
    pub fn sample_rate(&self) -> u32 {
        self.config.sample_rate
    }

    /// The channel count of the captured blocks (always honors the requested count).
    pub fn channels(&self) -> u16 {
        self.config.channels
    }

    /// The configured output sample format.
    pub fn sample_format(&self) -> SampleFormat {
        self.config.sample_format
    }

    /// The position of the capture on its clock, in milliseconds.
    pub fn position_ms(&self) -> u64 {
        if self.config.sample_rate == 0 {
            return 0;
        }
        self.frames * 1000 / u64::from(self.config.sample_rate)
    }

    /// Read the next block of captured audio at full lossless `f64` precision.
    pub fn read_block_f64(&mut self) -> Result<CaptureBlockF64, CaptureError> {
        let raw = self.stream.read_f64();
        let src_channels = usize::from(self.stream.channels().max(1));
        let target_channels = usize::from(self.config.channels.max(1));
        let mut samples = remap_channels_f64(&raw, src_channels, target_channels);
        apply_gain_f64(&mut samples, self.config.gain_db);
        let samples = match self.resampler.as_mut() {
            Some(resampler) => resampler.process(&samples),
            None => samples,
        };
        self.frames += (samples.len() / target_channels) as u64;
        Ok(CaptureBlockF64 {
            pts_ms: self.position_ms(),
            sample_rate: self.config.sample_rate,
            channels: self.config.channels,
            sample_format: self.config.sample_format,
            samples,
        })
    }

    /// Read the next block of captured audio as 16-bit PCM.
    ///
    /// The block carries the position it reaches on the capture clock, so a
    /// recorder can place it against the video it was captured with.
    pub fn read_block(&mut self) -> Result<CaptureBlock, CaptureError> {
        let block = self.read_block_f64()?;
        Ok(CaptureBlock {
            pts_ms: block.pts_ms,
            sample_rate: block.sample_rate,
            channels: block.channels,
            samples: f64_to_i16_samples(&block.samples),
        })
    }
}

/// Remap interleaved normalized `f64` audio from `from_channels` to
/// `to_channels` without losing sample precision.
pub fn remap_channels_f64(
    samples: &[f64],
    from_channels: usize,
    to_channels: usize,
) -> Vec<f64> {
    let from = from_channels.max(1);
    let to = to_channels.max(1);
    if from == to || samples.is_empty() {
        return samples.to_vec();
    }
    let frames = samples.len() / from;
    let mut out = Vec::with_capacity(frames * to);
    if from == 1 {
        for &s in &samples[..frames] {
            for _ in 0..to {
                out.push(s);
            }
        }
    } else if to == 1 {
        let inv = 1.0 / from as f64;
        for frame in samples.chunks_exact(from) {
            let sum: f64 = frame.iter().copied().sum();
            out.push(sum * inv);
        }
    } else if from > to {
        for frame in samples.chunks_exact(from) {
            out.extend_from_slice(&frame[..to]);
        }
    } else {
        for frame in samples.chunks_exact(from) {
            out.extend_from_slice(frame);
            for _ in from..to {
                out.push(0.0);
            }
        }
    }
    out
}

/// Apply an input gain in decibels to 16-bit captured samples.
pub fn apply_gain(samples: &mut [i16], gain_db: f64) {
    if gain_db == 0.0 {
        return;
    }
    let factor = 10f64.powf(gain_db / 20.0);
    for sample in samples.iter_mut() {
        let scaled = (*sample as f64 * factor).round();
        *sample = scaled.clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16;
    }
}

/// Apply an input gain in decibels to normalized `f64` captured samples.
pub fn apply_gain_f64(samples: &mut [f64], gain_db: f64) {
    if gain_db == 0.0 {
        return;
    }
    let factor = 10f64.powf(gain_db / 20.0);
    for sample in samples.iter_mut() {
        *sample = (*sample * factor).clamp(-1.0, 1.0);
    }
}

/// A 16-bit rate conversion that keeps its phase across the blocks it is fed.
#[allow(dead_code)]
pub(crate) struct Resampler {
    channels: usize,
    /// The source frames one output frame spans.
    step: f64,
    /// The position of the next output frame inside the pending frames.
    position: f64,
    /// The source frames that have not been consumed yet.
    pending: Vec<i16>,
}

#[allow(dead_code)]
impl Resampler {
    pub(crate) fn new(source_rate: u32, target_rate: u32, channels: usize) -> Self {
        Self {
            channels: channels.max(1),
            step: f64::from(source_rate) / f64::from(target_rate.max(1)),
            position: 0.0,
            pending: Vec::new(),
        }
    }

    /// Convert a block of source samples into the target rate.
    pub(crate) fn process(&mut self, source: &[i16]) -> Vec<i16> {
        self.pending.extend_from_slice(source);
        let channels = self.channels;
        let mut out = Vec::new();
        loop {
            let index = self.position.floor() as usize;
            // The interpolation needs the frame after the one it reads.
            if (index + 2) * channels > self.pending.len() {
                break;
            }
            let fraction = self.position - index as f64;
            let base = index * channels;
            let next = base + channels;
            for channel in 0..channels {
                let first = self.pending[base + channel] as f64;
                let second = self.pending[next + channel] as f64;
                let value = first + (second - first) * fraction;
                out.push(value.round().clamp(f64::from(i16::MIN), f64::from(i16::MAX)) as i16);
            }
            self.position += self.step;
        }
        // Drop the frames the output consumed and carry the rest into the
        // next block, so the conversion does not restart at every block.
        let consumed = (self.position.floor() as usize).min(self.pending.len() / channels);
        if consumed > 0 {
            self.pending.drain(..consumed * channels);
            self.position -= consumed as f64;
        }
        out
    }
}

/// A full-precision `f64` rate conversion that keeps its phase across blocks
/// without quantizing 24-bit/32-bit/float32 input.
pub struct ResamplerF64 {
    channels: usize,
    step: f64,
    position: f64,
    pending: Vec<f64>,
}

impl ResamplerF64 {
    pub fn new(source_rate: u32, target_rate: u32, channels: usize) -> Self {
        Self {
            channels: channels.max(1),
            step: f64::from(source_rate) / f64::from(target_rate.max(1)),
            position: 0.0,
            pending: Vec::new(),
        }
    }

    pub fn process(&mut self, source: &[f64]) -> Vec<f64> {
        self.pending.extend_from_slice(source);
        let channels = self.channels;
        let mut out = Vec::new();
        loop {
            let index = self.position.floor() as usize;
            if (index + 2) * channels > self.pending.len() {
                break;
            }
            let fraction = self.position - index as f64;
            let base = index * channels;
            let next = base + channels;
            for channel in 0..channels {
                let first = self.pending[base + channel];
                let second = self.pending[next + channel];
                let value = first + (second - first) * fraction;
                out.push(value.clamp(-1.0, 1.0));
            }
            self.position += self.step;
        }
        let consumed = (self.position.floor() as usize).min(self.pending.len() / channels);
        if consumed > 0 {
            self.pending.drain(..consumed * channels);
            self.position -= consumed as f64;
        }
        out
    }
}

/// The level of a block of captured audio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// The loudest sample, from zero to one.
    pub peak: f32,
    /// The root mean square of the block, in decibels relative to full scale.
    pub rms_db: f32,
}

/// Streaming peak & multichannel RMS accumulator.
///
/// Always normalizes the sum of squares by the total number of individual
/// samples (`frames * channels`), never by frame count alone, so multichannel
/// signals never have their RMS inflated by `+10*log10(channels) dB`.
#[derive(Clone, Copy, Debug, Default)]
pub struct LevelAccumulator {
    peak: f32,
    sum_sq: f64,
    sample_count: u64,
}

impl LevelAccumulator {
    /// Accumulate a block of normalized `f64` samples across any channel count.
    pub fn push_f64(&mut self, samples: &[f64]) {
        for &value in samples {
            let abs = value.abs() as f32;
            if abs > self.peak {
                self.peak = abs;
            }
            self.sum_sq += value * value;
            self.sample_count += 1;
        }
    }

    /// Compute the peak and RMS dBFS across all accumulated samples.
    pub fn finish(&self) -> Level {
        let rms_db = if self.sample_count > 0 && self.sum_sq > 0.0 {
            let rms = (self.sum_sq / self.sample_count as f64).sqrt();
            20.0 * rms.log10() as f32
        } else {
            -120.0
        };
        Level {
            peak: self.peak,
            rms_db,
        }
    }
}

/// Measure the level of 16-bit captured samples.
pub fn measure_level(samples: &[i16]) -> Level {
    let mut acc = LevelAccumulator::default();
    let f64_samples: Vec<f64> = samples.iter().map(|&s| f64::from(s) / 32_768.0).collect();
    acc.push_f64(&f64_samples);
    acc.finish()
}

/// Measure the level of normalized `f64` captured samples across any channel count.
pub fn measure_level_f64(samples: &[f64]) -> Level {
    let mut acc = LevelAccumulator::default();
    acc.push_f64(samples);
    acc.finish()
}

/// A streaming RIFF WAVE writer for captured audio supporting 16-bit, 24-bit,
/// 32-bit integer PCM, and 32-bit IEEE float PCM.
pub struct WavWriter {
    file: Option<std::fs::File>,
    path: PathBuf,
    sample_rate: u32,
    channels: u16,
    sample_format: SampleFormat,
    /// The number of sample bytes written so far.
    bytes: u64,
}

impl WavWriter {
    /// Create a 16-bit PCM WAVE file and write the initial header.
    pub fn create(path: &Path, sample_rate: u32, channels: u16) -> std::io::Result<Self> {
        Self::create_with_format(path, sample_rate, channels, SampleFormat::S16Le)
    }

    /// Create a WAVE file carrying `sample_format` and write the initial header.
    pub fn create_with_format(
        path: &Path,
        sample_rate: u32,
        channels: u16,
        sample_format: SampleFormat,
    ) -> std::io::Result<Self> {
        let mut file = std::fs::File::create(path)?;
        if let Err(err) = file.write_all(&wav_header_for_format(
            sample_rate,
            channels,
            sample_format,
            0,
        )) {
            drop(file);
            let _ = std::fs::remove_file(path);
            return Err(err);
        }
        Ok(Self {
            file: Some(file),
            path: path.to_path_buf(),
            sample_rate,
            channels,
            sample_format,
            bytes: 0,
        })
    }

    /// Append 16-bit captured samples to the file.
    pub fn write_samples(&mut self, samples: &[i16]) -> std::io::Result<()> {
        if self.sample_format == SampleFormat::S16Le {
            let mut raw = Vec::with_capacity(samples.len() * 2);
            for sample in samples {
                raw.extend_from_slice(&sample.to_le_bytes());
            }
            let file = self
                .file
                .as_mut()
                .ok_or_else(|| std::io::Error::other("The WAVE file is already closed"))?;
            file.write_all(&raw)?;
            self.bytes += raw.len() as u64;
            return Ok(());
        }
        let converted: Vec<f64> = samples.iter().map(|&s| f64::from(s) / 32_768.0).collect();
        self.write_f64_samples(&converted)
    }

    /// Append lossless normalized `f64` captured samples encoded into the
    /// writer's configured [`SampleFormat`].
    pub fn write_f64_samples(&mut self, samples: &[f64]) -> std::io::Result<()> {
        let mut raw = Vec::with_capacity(samples.len() * self.sample_format.bytes_per_sample());
        encode_samples_f64(self.sample_format, samples, &mut raw);
        let file = self
            .file
            .as_mut()
            .ok_or_else(|| std::io::Error::other("The WAVE file is already closed"))?;
        file.write_all(&raw)?;
        self.bytes += raw.len() as u64;
        Ok(())
    }

    /// Write the final header and close the file.
    ///
    /// If finalization fails for any reason (such as a RIFF 4 GiB overflow or
    /// I/O error), the file handle is closed and the partial output file is
    /// removed so no corrupt recording is left behind.
    pub fn finish(mut self) -> std::io::Result<()> {
        let result = (|| {
            if self.bytes > u64::from(u32::MAX) - 36 {
                return Err(std::io::Error::other(
                    "The captured audio is longer than a RIFF file can hold",
                ));
            }
            let file = self
                .file
                .as_mut()
                .ok_or_else(|| std::io::Error::other("The WAVE file is already closed"))?;
            file.seek(SeekFrom::Start(0))?;
            file.write_all(&wav_header_for_format(
                self.sample_rate,
                self.channels,
                self.sample_format,
                self.bytes as u32,
            ))?;
            file.flush()
        })();
        // Close the file handle before cleanup so removal succeeds on Windows.
        drop(self.file.take());
        if result.is_err() {
            let _ = std::fs::remove_file(&self.path);
        }
        result
    }

    /// Close and discard the partial output file without finalizing it.
    pub fn abort(mut self) {
        drop(self.file.take());
        let _ = std::fs::remove_file(&self.path);
    }

    #[cfg(test)]
    #[allow(dead_code)]
    pub(crate) fn set_bytes_for_test(&mut self, bytes: u64) {
        self.bytes = bytes;
    }
}

/// The RIFF WAVE header of a 16-bit PCM file.
#[allow(dead_code)]
pub(crate) fn wav_header(sample_rate: u32, channels: u16, data_bytes: u32) -> [u8; 44] {
    wav_header_for_format(sample_rate, channels, SampleFormat::S16Le, data_bytes)
}

/// The RIFF WAVE header for any supported [`SampleFormat`].
pub(crate) fn wav_header_for_format(
    sample_rate: u32,
    channels: u16,
    sample_format: SampleFormat,
    data_bytes: u32,
) -> [u8; 44] {
    let mut header = [0u8; 44];
    let bytes_per_sample = sample_format.bytes_per_sample() as u16;
    let block_align = channels.saturating_mul(bytes_per_sample);
    let byte_rate = sample_rate.saturating_mul(u32::from(block_align));
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&(36u32.saturating_add(data_bytes)).to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&sample_format.wav_format_tag().to_le_bytes());
    header[22..24].copy_from_slice(&channels.to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&byte_rate.to_le_bytes());
    header[32..34].copy_from_slice(&block_align.to_le_bytes());
    header[34..36].copy_from_slice(&sample_format.bits_per_sample().to_le_bytes());
    header[36..40].copy_from_slice(b"data");
    header[40..44].copy_from_slice(&data_bytes.to_le_bytes());
    header
}

/// The parts of a capture the operation reports.
#[derive(Clone, Debug, PartialEq)]
pub struct CaptureReport {
    /// The device the capture opened.
    pub device: String,
    /// The backend the device was opened on.
    pub backend: InputBackend,
    /// The rate the captured audio carries.
    pub sample_rate: u32,
    /// The channel count of the captured audio.
    pub channels: u16,
    /// The PCM sample encoding carried by the capture.
    pub sample_format: SampleFormat,
    /// The number of frames captured.
    pub frames: u64,
    /// The length of the capture in milliseconds.
    pub duration_ms: u64,
    /// The loudest sample of the capture.
    pub peak: f32,
    /// The root mean square of the capture, in decibels relative to full scale.
    pub rms_db: f32,
    /// The file the capture was written to.
    pub output: Option<String>,
}

impl CaptureReport {
    /// The report as the operation returns it.
    pub fn to_json(&self) -> Value {
        json!({
            "device": self.device,
            "backend": self.backend.name(),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "sample_format": self.sample_format.name(),
            "frames": self.frames,
            "duration_ms": self.duration_ms,
            "peak": self.peak,
            "rms_db": self.rms_db,
            "output": self.output,
        })
    }
}

/// The devices the operation reports.
pub fn devices_to_json(devices: &[InputDevice]) -> Value {
    json!({
        "count": devices.len(),
        "devices": devices
            .iter()
            .map(|device| json!({
                "id": device.id,
                "name": device.name,
                "backend": device.backend.name(),
                "channels": device.channels,
                "sample_rate": device.sample_rate,
                "is_default": device.is_default,
                "min_channels": device.min_channels,
                "max_channels": device.max_channels,
                "min_sample_rate": device.min_sample_rate,
                "max_sample_rate": device.max_sample_rate,
                "sample_formats": device
                    .sample_formats
                    .iter()
                    .map(|f| f.name())
                    .collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>(),
    })
}

/// Read the capture settings out of an operation request without artificial
/// operational ceilings.
pub fn config_from_request(request: &Value) -> R<CaptureConfig> {
    let device = request
        .get("device")
        .map(|value| {
            value
                .as_str()
                .map(str::trim)
                .ok_or_else(|| "The audio input device must be text".to_string())
        })
        .transpose()?
        .unwrap_or_default()
        .to_owned();
    let sample_rate = match request.get("sample_rate") {
        None | Some(Value::Null) => PIPELINE_RATE,
        Some(value) => value
            .as_u64()
            .filter(|rate| *rate > 0 && *rate <= u64::from(u32::MAX))
            .ok_or_else(|| {
                "The audio input sample rate must be a positive integer (at least 1 Hz)"
            })? as u32,
    };
    let channels = match request.get("channels") {
        None | Some(Value::Null) => 2,
        Some(value) => value
            .as_u64()
            .filter(|count| *count > 0 && *count <= u64::from(u16::MAX))
            .ok_or_else(|| "The audio input channel count must be at least 1")?
            as u16,
    };
    let sample_format = match request.get("sample_format") {
        None | Some(Value::Null) => SampleFormat::S16Le,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or_else(|| "The audio input sample format must be text".to_string())?;
            SampleFormat::parse(text).ok_or_else(|| {
                format!(
                    "Unsupported audio input sample format '{text}'; choose s16le, s24le, s32le, or f32le"
                )
            })?
        }
    };
    let gain_db = match request.get("gain_db") {
        None | Some(Value::Null) => 0.0,
        Some(value) => value
            .as_f64()
            .filter(|gain| gain.is_finite())
            .ok_or_else(|| "The audio input gain must be a number of decibels")?,
    };
    let stall_timeout_ms = match request.get("stall_timeout_ms") {
        None | Some(Value::Null) => DEFAULT_STALL_TIMEOUT_MS,
        Some(value) => value.as_u64().ok_or_else(|| {
            "The audio input stall_timeout_ms must be a non-negative integer number of milliseconds"
        })?,
    };
    let mid_stream_stall_timeout_ms = match request.get("mid_stream_stall_timeout_ms") {
        None | Some(Value::Null) => DEFAULT_MID_STREAM_STALL_TIMEOUT_MS,
        Some(value) => value.as_u64().ok_or_else(|| {
            "The audio input mid_stream_stall_timeout_ms must be a non-negative integer number of milliseconds"
        })?,
    };
    Ok(CaptureConfig {
        device,
        sample_rate,
        channels,
        sample_format,
        gain_db,
        stall_timeout_ms,
        mid_stream_stall_timeout_ms,
    })
}

/// Convert a requested capture duration in milliseconds at `sample_rate` Hz
/// into the exact target frame count to capture.
pub fn target_frames_for_duration(sample_rate: u32, duration_ms: u64) -> u64 {
    let numerator = u128::from(sample_rate.max(1)) * u128::from(duration_ms.max(1));
    let rounded = (numerator + 500) / 1_000;
    rounded.max(1).min(u128::from(u64::MAX)) as u64
}

/// Capture the device for the requested time and report what it heard.
///
/// The audio is written to `output` as it arrives, so a long capture does not
/// have to be held in memory.
pub fn capture_to_file(
    config: &CaptureConfig,
    output: &Path,
    duration_ms: u64,
    overwrite: bool,
) -> R<CaptureReport> {
    let target_frames = target_frames_for_duration(config.sample_rate, duration_ms);
    capture_frames_to_file(config, output, target_frames, overwrite)
}

/// Capture an exact number of frames from the device into `output`.
pub fn capture_frames_to_file(
    config: &CaptureConfig,
    output: &Path,
    target_frames: u64,
    overwrite: bool,
) -> R<CaptureReport> {
    if target_frames == 0 {
        return Err("The audio input capture frame count must be at least 1".into());
    }
    if output.exists() && !overwrite {
        return Err(format!(
            "The audio input capture file {} already exists",
            output.display()
        ));
    }
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", parent.display()))?;
        }
    }
    let mut capture = Capture::open(config.clone()).map_err(|e| e.to_string())?;
    let mut writer = WavWriter::create_with_format(
        output,
        config.sample_rate,
        capture.channels(),
        config.sample_format,
    )
    .map_err(|e| format!("{}: {e}", output.display()))?;
    let stall_timeouts = config.stall_timeouts();
    let report = match run_capture(&mut capture, target_frames, stall_timeouts, Some(&mut writer)) {
        Ok(report) => report,
        Err(reason) => {
            // Close the handle before removing so cleanup never fails on Windows.
            writer.abort();
            return Err(reason);
        }
    };
    writer
        .finish()
        .map_err(|e| format!("{}: {e}", output.display()))?;
    Ok(report)
}

/// Capture the device for the requested time without writing a file.
pub fn capture_level(config: &CaptureConfig, duration_ms: u64) -> R<CaptureReport> {
    let target_frames = target_frames_for_duration(config.sample_rate, duration_ms);
    capture_frames_level(config, target_frames)
}

/// Capture an exact number of frames without writing a file.
///
/// Streams blocks directly through [`LevelAccumulator`] under an R16
/// [`BudgetLease`] without retaining historical samples in memory.
pub fn capture_frames_level(
    config: &CaptureConfig,
    target_frames: u64,
) -> R<CaptureReport> {
    if target_frames == 0 {
        return Err("The audio input capture frame count must be at least 1".into());
    }
    let mut capture = Capture::open(config.clone()).map_err(|e| e.to_string())?;
    let stall_timeouts = config.stall_timeouts();
    run_capture(&mut capture, target_frames, stall_timeouts, None)
}

/// Run the capture loop until `target_frames` frames have been captured.
fn run_capture(
    capture: &mut Capture,
    target_frames: u64,
    stall_timeouts: StallTimeouts,
    writer: Option<&mut WavWriter>,
) -> R<CaptureReport> {
    let device_label = capture.device_label().to_owned();
    let backend = capture.backend();
    let sample_rate = capture.sample_rate();
    let channels = capture.channels().max(1);
    let sample_format = capture.sample_format();
    run_capture_from_source(
        target_frames,
        sample_rate,
        channels,
        sample_format,
        &device_label,
        backend,
        stall_timeouts,
        writer,
        || {
            capture
                .read_block_f64()
                .map(|b| b.samples)
                .map_err(|e| e.to_string())
        },
    )
}

/// Core frame-exact capture loop decoupled from the OS stream handle so unit
/// tests can verify exact frame capture, multichannel RMS, 24-bit WAV writing,
/// R16 streaming memory-budget accounting, and runtime-configurable stall refusal
/// on real output files.
#[allow(clippy::too_many_arguments)]
pub(crate) fn run_capture_from_source<F>(
    target_frames: u64,
    sample_rate: u32,
    channels: u16,
    sample_format: SampleFormat,
    device_label: &str,
    backend: InputBackend,
    stall_timeouts: StallTimeouts,
    mut writer: Option<&mut WavWriter>,
    mut read_next: F,
) -> R<CaptureReport>
where
    F: FnMut() -> R<Vec<f64>>,
{
    let target_frames = target_frames.max(1);
    let ch = usize::from(channels.max(1));
    let budget_scope = if writer.is_some() {
        "audio_input_capture:capture"
    } else {
        "audio_input_capture:probe"
    };
    let mut block_lease = BudgetLease::empty();
    let mut acc = LevelAccumulator::default();
    let mut frames_captured = 0u64;
    let mut last_audio_at = Instant::now();

    while frames_captured < target_frames {
        let block = read_next()?;
        let block_frames = block.len() / ch;
        if block_frames == 0 {
            drop(block);
            block_lease.release();
            let limit = if frames_captured == 0 {
                stall_timeouts.initial
            } else {
                stall_timeouts.mid_stream
            };
            if let Some(limit) = limit {
                if last_audio_at.elapsed() >= limit {
                    if frames_captured == 0 {
                        return Err(format!(
                            "The audio input device '{device_label}' delivered no audio"
                        ));
                    }
                    return Err(format!(
                        "The audio input device '{device_label}' stalled after {frames_captured} of {target_frames} frames"
                    ));
                }
            }
            let sleep_for = limit.map_or(Duration::from_millis(5), |l| l.min(Duration::from_millis(5)));
            std::thread::sleep(sleep_for);
            continue;
        }
        last_audio_at = Instant::now();
        let remaining = target_frames - frames_captured;
        let take_frames = remaining.min(block_frames as u64) as usize;
        let block_bytes = (block.capacity().max(block.len()) as u64)
            .checked_mul(std::mem::size_of::<f64>() as u64)
            .ok_or_else(|| {
                "Audio input capture block size overflows memory accounting".to_string()
            })?;
        let writer_bytes = if writer.is_some() {
            (take_frames as u64)
                .checked_mul(ch as u64)
                .and_then(|count| count.checked_mul(sample_format.bytes_per_sample() as u64))
                .ok_or_else(|| {
                    "Audio input capture write buffer overflows memory accounting".to_string()
                })?
        } else {
            0
        };
        let live_bytes = block_bytes.checked_add(writer_bytes).ok_or_else(|| {
            "Audio input capture buffer size overflows memory accounting".to_string()
        })?;
        block_lease.resize(budget_scope, live_bytes, false)?;
        {
            let slice = &block[..take_frames * ch];
            acc.push_f64(slice);
            frames_captured += take_frames as u64;
            if let Some(writer) = writer.as_deref_mut() {
                writer.write_f64_samples(slice).map_err(|e| e.to_string())?;
            }
        }
        drop(block);
        block_lease.release();
    }

    let level = acc.finish();
    let duration_ms = if sample_rate > 0 {
        ((u128::from(frames_captured) * 1_000 + u128::from(sample_rate) / 2)
            / u128::from(sample_rate)) as u64
    } else {
        0
    };
    Ok(CaptureReport {
        device: device_label.to_owned(),
        backend,
        sample_rate,
        channels: channels.max(1),
        sample_format,
        frames: frames_captured,
        duration_ms,
        peak: level.peak,
        rms_db: level.rms_db,
        output: None,
    })
}

/// The device names the operation offers.
pub fn device_choices() -> Vec<String> {
    list_devices()
        .into_iter()
        .map(|device| device.id)
        .collect()
}

/// Run one audio input capture operation.
///
/// The actions are `list_devices`, `capture` and `probe`. The capture action
/// writes the audio it hears to a WAVE file and reports the level it found.
pub fn operation(request: &Value) -> R<Value> {
    let action = request
        .get("action")
        .map(|value| {
            value
                .as_str()
                .unwrap_or_default()
                .trim()
                .to_ascii_lowercase()
        })
        .unwrap_or_default();
    match action.as_str() {
        "list_devices" => Ok(devices_to_json(&list_devices())),
        "capture" => {
            let config = config_from_request(request)?;
            let output = request
                .get("output")
                .map(|value| {
                    value
                        .as_str()
                        .map(str::trim)
                        .filter(|value| !value.is_empty())
                        .ok_or_else(|| "The audio input capture output must be a path".to_string())
                })
                .transpose()?
                .ok_or_else(|| {
                    "The audio input capture action needs an output path".to_string()
                })?;
            let target_frames = capture_length_from_request(request, config.sample_rate)?;
            let overwrite = request
                .get("overwrite")
                .map(|value| value.as_bool().unwrap_or(false))
                .unwrap_or(false);
            let mut report = capture_frames_to_file(
                &config,
                Path::new(output),
                target_frames,
                overwrite,
            )?;
            report.output = Some(output.to_owned());
            Ok(report.to_json())
        }
        "probe" => {
            let config = config_from_request(request)?;
            let target_frames = capture_length_from_request(request, config.sample_rate)?;
            Ok(capture_frames_level(&config, target_frames)?.to_json())
        }
        "" => Err(
            "The audio input capture operation needs an action: list_devices, capture or probe."
                .into(),
        ),
        other => Err(format!(
            "The audio input capture operation has no {other} action."
        )),
    }
}

/// Resolve the requested frame count from `frames` and/or `duration_ms`.
fn capture_length_from_request(request: &Value, sample_rate: u32) -> R<u64> {
    let explicit_frames = match request.get("frames") {
        None | Some(Value::Null) => None,
        Some(value) => Some(
            value
                .as_u64()
                .filter(|frames| *frames > 0)
                .ok_or_else(|| {
                    "The audio input capture frame count must be at least 1".to_string()
                })?,
        ),
    };
    let duration_ms = duration_from_request(request)?;
    if let Some(frames) = explicit_frames {
        Ok(frames)
    } else {
        Ok(target_frames_for_duration(sample_rate, duration_ms))
    }
}

/// The capture time the request asks for (no artificial upper duration ceiling).
pub(crate) fn duration_from_request(request: &Value) -> R<u64> {
    match request.get("duration_ms") {
        None | Some(Value::Null) => Ok(1_000),
        Some(value) => value
            .as_u64()
            .filter(|millis| *millis > 0)
            .ok_or_else(|| "The audio input capture duration must be at least 1 ms".to_string()),
    }
}

/// Read any supported RIFF WAVE file (16-bit, 24-bit, 32-bit PCM, or 32-bit
/// IEEE float) into lossless normalized `f64` samples.
pub fn read_wav_f64(path: &Path) -> R<(u32, u16, SampleFormat, Vec<f64>)> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut header = [0u8; 44];
    file.read_exact(&mut header)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err(format!("{} is not a RIFF WAVE file", path.display()));
    }
    let format_tag = u16::from_le_bytes([header[20], header[21]]);
    let channels = u16::from_le_bytes([header[22], header[23]]);
    let sample_rate = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
    let bits = u16::from_le_bytes([header[34], header[35]]);
    let sample_format = match (format_tag, bits) {
        (1, 16) => SampleFormat::S16Le,
        (1, 24) => SampleFormat::S24Le,
        (1, 32) => SampleFormat::S32Le,
        (3, 32) => SampleFormat::F32Le,
        _ => {
            return Err(format!(
                "{} carries unsupported WAVE format tag {format_tag} / {bits} bits",
                path.display()
            ))
        }
    };
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let mut samples = Vec::new();
    decode_samples_f64(sample_format, &raw, &mut samples);
    Ok((sample_rate, channels, sample_format, samples))
}

/// Read the whole of a 16-bit WAVE file the capture wrote, for callers and tests.
pub fn read_wav(path: &Path) -> R<(u32, u16, Vec<i16>)> {
    let mut file = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut header = [0u8; 44];
    file.read_exact(&mut header)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err(format!("{} is not a RIFF WAVE file", path.display()));
    }
    let channels = u16::from_le_bytes([header[22], header[23]]);
    let sample_rate = u32::from_le_bytes([header[24], header[25], header[26], header[27]]);
    let bits = u16::from_le_bytes([header[34], header[35]]);
    if bits != 16 {
        return Err(format!(
            "{} carries {bits} bit samples, not 16 bit samples",
            path.display()
        ));
    }
    let mut raw = Vec::new();
    file.read_to_end(&mut raw)
        .map_err(|e| format!("{}: {e}", path.display()))?;
    let samples = raw
        .chunks_exact(2)
        .map(|chunk| i16::from_le_bytes([chunk[0], chunk[1]]))
        .collect();
    Ok((sample_rate, channels, samples))
}
