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
use std::path::Path;
use std::time::{Duration, Instant};

use disc_os_ffi::audio_input::InputStream;
use serde_json::{json, Value};

pub use disc_os_ffi::audio_input::{InputBackend, InputDevice};

pub type R<T> = Result<T, String>;

/// The rate the studio mixes, records and monitors in.
pub const PIPELINE_RATE: u32 = 48_000;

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
                write!(f, "The audio input device '{name}' is not available on this machine")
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
    /// The device the capture opens. An empty name opens the default device.
    pub device: String,
    /// The sample rate the capture asks the device for.
    pub sample_rate: u32,
    /// The channel count the capture asks the device for.
    pub channels: u16,
    /// The input gain in decibels applied to the captured samples.
    pub gain_db: f64,
}

impl Default for CaptureConfig {
    fn default() -> Self {
        Self {
            device: String::new(),
            sample_rate: PIPELINE_RATE,
            channels: 2,
            gain_db: 0.0,
        }
    }
}

/// One block of captured audio.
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
/// scoped failure of the capture alone. A name the host does not offer is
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
    if !devices.iter().any(|device| device.id == requested) {
        return Err(CaptureError::UnknownDevice(requested.to_owned()));
    }
    Ok(requested.to_owned())
}

/// A live capture from one input device.
pub struct Capture {
    stream: InputStream,
    config: CaptureConfig,
    /// The number of frames handed out so far.
    frames: u64,
    /// The conversion that keeps the capture on the pipeline rate.
    resampler: Option<Resampler>,
}

impl Capture {
    /// Open the capture on the chosen device.
    ///
    /// An empty device name opens the default device of the runtime. A
    /// machine without an input device reports [`CaptureError::NoInputDevice`]
    /// and no other source of a session is affected.
    pub fn open(config: CaptureConfig) -> Result<Self, CaptureError> {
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
        let stream = InputStream::open(&device, config.sample_rate, config.channels)
            .map_err(CaptureError::DeviceUnavailable)?;
        let device_rate = stream.sample_rate();
        let device_channels = stream.channels();
        let resampler = if device_rate > 0 && device_rate != config.sample_rate {
            Some(Resampler::new(
                device_rate,
                config.sample_rate,
                usize::from(device_channels.max(1)),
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

    /// The channel count of the captured blocks.
    pub fn channels(&self) -> u16 {
        self.stream.channels()
    }

    /// The position of the capture on its clock, in milliseconds.
    pub fn position_ms(&self) -> u64 {
        if self.config.sample_rate == 0 {
            return 0;
        }
        self.frames * 1000 / u64::from(self.config.sample_rate)
    }

    /// Read the next block of captured audio.
    ///
    /// The block carries the position it reaches on the capture clock, so a
    /// recorder can place it against the video it was captured with.
    pub fn read_block(&mut self) -> Result<CaptureBlock, CaptureError> {
        let samples = self.stream.read();
        let channels = self.stream.channels().max(1);
        let mut samples = samples;
        apply_gain(&mut samples, self.config.gain_db);
        let samples = match self.resampler.as_mut() {
            Some(resampler) => resampler.process(&samples),
            None => samples,
        };
        self.frames += (samples.len() / usize::from(channels)) as u64;
        Ok(CaptureBlock {
            pts_ms: self.position_ms(),
            sample_rate: self.config.sample_rate,
            channels,
            samples,
        })
    }
}

/// Apply an input gain in decibels to the captured samples.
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

/// A rate conversion that keeps its phase across the blocks it is fed.
pub(crate) struct Resampler {
    channels: usize,
    /// The source frames one output frame spans.
    step: f64,
    /// The position of the next output frame inside the pending frames.
    position: f64,
    /// The source frames that have not been consumed yet.
    pending: Vec<i16>,
}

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

/// The level of a block of captured audio.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Level {
    /// The loudest sample, from zero to one.
    pub peak: f32,
    /// The root mean square of the block, in decibels relative to full scale.
    pub rms_db: f32,
}

/// Measure the level of captured samples.
pub fn measure_level(samples: &[i16]) -> Level {
    if samples.is_empty() {
        return Level { peak: 0.0, rms_db: -120.0 };
    }
    let mut peak = 0f32;
    let mut sum = 0f64;
    for sample in samples {
        let value = *sample as f32 / 32768.0;
        peak = peak.max(value.abs());
        sum += f64::from(value) * f64::from(value);
    }
    let rms = (sum / samples.len() as f64).sqrt();
    let rms_db = if rms > 0.0 {
        20.0 * rms.log10() as f32
    } else {
        -120.0
    };
    Level { peak, rms_db }
}

/// A streaming RIFF WAVE writer for captured audio.
pub struct WavWriter {
    file: std::fs::File,
    sample_rate: u32,
    channels: u16,
    /// The number of sample bytes written so far.
    bytes: u64,
}

impl WavWriter {
    /// Create the file and write the header the capture will finish with.
    pub fn create(path: &Path, sample_rate: u32, channels: u16) -> std::io::Result<Self> {
        let mut file = std::fs::File::create(path)?;
        file.write_all(&wav_header(sample_rate, channels, 0))?;
        Ok(Self {
            file,
            sample_rate,
            channels,
            bytes: 0,
        })
    }

    /// Append captured samples to the file.
    pub fn write_samples(&mut self, samples: &[i16]) -> std::io::Result<()> {
        let mut raw = Vec::with_capacity(samples.len() * 2);
        for sample in samples {
            raw.extend_from_slice(&sample.to_le_bytes());
        }
        self.file.write_all(&raw)?;
        self.bytes += raw.len() as u64;
        Ok(())
    }

    /// Write the final header and close the file.
    pub fn finish(mut self) -> std::io::Result<()> {
        if self.bytes > u64::from(u32::MAX) {
            return Err(std::io::Error::other(
                "The captured audio is longer than a RIFF file can hold",
            ));
        }
        self.file.seek(SeekFrom::Start(0))?;
        self.file
            .write_all(&wav_header(self.sample_rate, self.channels, self.bytes as u32))?;
        self.file.flush()
    }
}

/// The RIFF WAVE header of a 16-bit PCM file.
pub(crate) fn wav_header(sample_rate: u32, channels: u16, data_bytes: u32) -> [u8; 44] {
    let mut header = [0u8; 44];
    let block_align = channels * 2;
    header[0..4].copy_from_slice(b"RIFF");
    header[4..8].copy_from_slice(&(36u32 + data_bytes).to_le_bytes());
    header[8..12].copy_from_slice(b"WAVE");
    header[12..16].copy_from_slice(b"fmt ");
    header[16..20].copy_from_slice(&16u32.to_le_bytes());
    header[20..22].copy_from_slice(&1u16.to_le_bytes());
    header[22..24].copy_from_slice(&channels.to_le_bytes());
    header[24..28].copy_from_slice(&sample_rate.to_le_bytes());
    header[28..32].copy_from_slice(&(sample_rate * u32::from(block_align)).to_le_bytes());
    header[32..34].copy_from_slice(&block_align.to_le_bytes());
    header[34..36].copy_from_slice(&16u16.to_le_bytes());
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
            }))
            .collect::<Vec<_>>(),
    })
}

/// Read the capture settings out of an operation request.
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
            .filter(|rate| *rate > 0 && *rate <= 384_000)
            .ok_or_else(|| "The audio input sample rate must be between 1 and 384000")?
            as u32,
    };
    let channels = match request.get("channels") {
        None | Some(Value::Null) => 2,
        Some(value) => value
            .as_u64()
            .filter(|count| *count > 0 && *count <= 8)
            .ok_or_else(|| "The audio input channel count must be between 1 and 8")?
            as u16,
    };
    let gain_db = match request.get("gain_db") {
        None | Some(Value::Null) => 0.0,
        Some(value) => value
            .as_f64()
            .filter(|gain| gain.is_finite())
            .ok_or_else(|| "The audio input gain must be a number of decibels")?,
    };
    Ok(CaptureConfig {
        device,
        sample_rate,
        channels,
        gain_db,
    })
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
    let mut writer = WavWriter::create(output, config.sample_rate, capture.channels())
        .map_err(|e| format!("{}: {e}", output.display()))?;
    let (report, _) = match run_capture(&mut capture, duration_ms, Some(&mut writer)) {
        Ok(outcome) => outcome,
        Err(reason) => {
            // A refused capture leaves no file behind.
            let _ = std::fs::remove_file(output);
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
    let mut capture = Capture::open(config.clone()).map_err(|e| e.to_string())?;
    let (report, _) = run_capture(&mut capture, duration_ms, None)?;
    Ok(report)
}

/// Run the capture loop until the requested time has passed.
fn run_capture(
    capture: &mut Capture,
    duration_ms: u64,
    mut writer: Option<&mut WavWriter>,
) -> R<(CaptureReport, Vec<i16>)> {
    let deadline = Instant::now() + Duration::from_millis(duration_ms.max(1));
    let mut samples: Vec<i16> = Vec::new();
    let mut peak = 0f32;
    let mut sum = 0f64;
    let mut count = 0u64;
    while Instant::now() < deadline {
        let block = capture.read_block().map_err(|e| e.to_string())?;
        if block.samples.is_empty() {
            // The device had nothing to hand over yet; give it a moment.
            std::thread::sleep(Duration::from_millis(5));
            continue;
        }
        for sample in &block.samples {
            let value = *sample as f64 / 32768.0;
            peak = peak.max(value.abs() as f32);
            sum += value * value;
        }
        count += block.samples.len() as u64 / u64::from(block.channels.max(1));
        if let Some(writer) = writer.as_deref_mut() {
            writer
                .write_samples(&block.samples)
                .map_err(|e| e.to_string())?;
        } else {
            samples.extend_from_slice(&block.samples);
        }
    }
    let rms_db = if count > 0 && sum > 0.0 {
        20.0 * (sum / count as f64).sqrt().log10() as f32
    } else {
        -120.0
    };
    if count == 0 {
        // The device was named and opened but never handed over a frame. The
        // capture is refused rather than reported as an empty recording, so
        // the caller knows the device gave nothing.
        return Err(format!(
            "The audio input device '{}' delivered no audio",
            capture.device_label()
        ));
    }
    Ok((
        CaptureReport {
            device: capture.device_label().to_owned(),
            backend: capture.backend(),
            sample_rate: capture.sample_rate(),
            channels: capture.channels(),
            frames: count,
            duration_ms: capture.position_ms(),
            peak,
            rms_db,
            output: None,
        },
        samples,
    ))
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
            let duration_ms = duration_from_request(request)?;
            let overwrite = request
                .get("overwrite")
                .map(|value| value.as_bool().unwrap_or(false))
                .unwrap_or(false);
            let mut report = capture_to_file(&config, Path::new(output), duration_ms, overwrite)?;
            report.output = Some(output.to_owned());
            Ok(report.to_json())
        }
        "probe" => {
            let config = config_from_request(request)?;
            let duration_ms = duration_from_request(request)?;
            Ok(capture_level(&config, duration_ms)?.to_json())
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

/// The capture time the request asks for.
fn duration_from_request(request: &Value) -> R<u64> {
    match request.get("duration_ms") {
        None | Some(Value::Null) => Ok(1_000),
        Some(value) => value
            .as_u64()
            .filter(|millis| *millis > 0 && *millis <= 3_600_000)
            .ok_or_else(|| "The audio input capture duration must be between 1 and 3600000 ms".to_string()),
    }
}
/// Read the whole of a file the capture wrote, for the tests that verify it.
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
