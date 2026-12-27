//! OBS-style desktop audio loopback capture.
//!
//! Captures the machine's output audio as a studio source: either the whole OS
//! output mix (a monitor device) or one application's own output stream. The
//! capture runs in-process through the platform audio server - PipeWire on
//! Linux, WASAPI on Windows - with no external capture program. Audio is
//! converted to the requested sample rate and channel layout, shifted by an
//! optional sync offset, written to a file, or routed into a mixer track. The
//! bounded capture queue never drops audio: it grows up to a one-second budget
//! and the capture loop drains it as fast as it is produced.

use crate::studio_audio_mixer::{Block, Mixer, MixReport, TrackSettings};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type R<T> = Result<T, String>;

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// The sample rate the platform audio server delivers desktop audio at.
pub const NATIVE_SAMPLE_RATE: u32 = 48_000;
/// The channel count the platform audio server delivers desktop audio at.
pub const NATIVE_CHANNELS: u16 = 2;
/// The bounded capture queue budget in interleaved samples: one second.
pub const QUEUE_LIMIT_SAMPLES: usize = NATIVE_SAMPLE_RATE as usize * NATIVE_CHANNELS as usize;
/// One capture chunk handed to the mixer and the file writer, in frames.
pub const CAPTURE_CHUNK_FRAMES: usize = 4_800;

fn value_kind(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "a string",
        Value::Array(_) => "an array",
        Value::Object(_) => "an object",
    }
}

fn text<'a>(input: &'a Value, key: &str) -> R<Option<&'a str>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => Ok(Some(s)),
        Some(other) => Err(format!("{key} must be a string, found {}", value_kind(other))),
    }
}

fn number(input: &Value, key: &str, default: u64) -> R<u64> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_u64()
            .ok_or_else(|| format!("{key} must be a whole number, found {n}")),
        Some(other) => Err(format!("{key} must be a number, found {}", value_kind(other))),
    }
}

fn floating(input: &Value, key: &str, default: f64) -> R<f64> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Number(n)) => n
            .as_f64()
            .ok_or_else(|| format!("{key} must be a number, found {n}")),
        Some(other) => Err(format!("{key} must be a number, found {}", value_kind(other))),
    }
}

/// Read a duration in milliseconds, returning `None` when the key is absent.
fn duration_ms(input: &Value, key: &str) -> R<Option<Duration>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => n
            .as_u64()
            .map(|ms| Duration::from_millis(ms))
            .ok_or_else(|| format!("{key} must be a whole number of milliseconds, found {n}"))
            .map(Some),
        Some(other) => Err(format!("{key} must be a number of milliseconds, found {}", value_kind(other))),
    }
}

/// One capturable desktop audio source.
#[derive(Clone, Debug, PartialEq)]
pub struct Device {
    /// The stable selector: a PipeWire node id or a WASAPI device id.
    pub id: String,
    /// The device name.
    pub name: String,
    /// A human readable description.
    pub description: String,
    /// `"monitor"` for the OS output mix, `"application"` for one app's stream.
    pub kind: String,
    /// The owning application, for an application source.
    pub application: Option<String>,
    /// The owning process id, for an application source.
    pub process_id: Option<String>,
    /// The device sample rate.
    pub sample_rate: u32,
    /// The device channel count.
    pub channels: u16,
    /// Whether this is the system default output.
    pub is_default: bool,
}

impl Device {
    fn to_json(&self) -> Value {
        json!({
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "kind": self.kind,
            "application": self.application,
            "process_id": self.process_id,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "is_default": self.is_default,
        })
    }
}

/// A live desktop audio capture source.
///
/// Implementations read interleaved 32-bit float frames from the platform
/// audio server. The trait is object safe so the capture engine can run against
/// a real device or a deterministic fixture in tests.
pub trait CaptureSource: Send {
    /// Drain every frame buffered since the last call.
    fn read(&self) -> Result<Vec<f32>, String>;
    /// The total frames captured since the source opened.
    fn frames_captured(&self) -> u64;
    /// Whether the source is still delivering audio.
    fn is_running(&self) -> bool;
    /// The sample rate the source delivers at.
    fn sample_rate(&self) -> u32;
    /// The channel count the source delivers at.
    fn channels(&self) -> u16;
    /// A short human readable description of the source.
    fn describe(&self) -> String;
}

#[cfg(target_os = "linux")]
mod platform {
    use super::{CaptureSource, Device, R};
    use disc_os_ffi::audio_desktop::{self as pipewire, AudioDeviceInfo, DesktopCapture, DeviceKind};

    /// List every PipeWire monitor and application output.
    pub fn enumerate() -> R<Vec<Device>> {
        pipewire::enumerate()
            .map(|infos| infos.into_iter().map(from_info).collect())
    }

    fn from_info(info: AudioDeviceInfo) -> Device {
        Device {
            id: info.node_id.to_string(),
            name: info.name,
            description: info.description,
            kind: match info.kind {
                DeviceKind::Monitor => "monitor".to_string(),
                DeviceKind::Application => "application".to_string(),
            },
            application: info.application,
            process_id: info.process_id.map(|pid| pid.to_string()),
            sample_rate: info.sample_rate,
            channels: info.channels,
            is_default: info.is_default,
        }
    }

    /// Resolve a selector to the node ids to tap. `None` follows the default
    /// device; an id taps that exact node; a name matches the first device with
    /// that name.
    pub fn resolve_nodes(device: Option<&str>, device_name: Option<&str>) -> R<Vec<u32>> {
        if let Some(id) = device {
            let node = id
                .parse::<u32>()
                .map_err(|_| format!("desktop audio device id must be a node number: {id}"))?;
            return Ok(vec![node]);
        }
        let devices = enumerate()?;
        if let Some(name) = device_name {
            if let Some(found) = devices.iter().find(|d| d.name == name) {
                return Ok(vec![found.id.parse().map_err(|_| "bad node id".to_string())?]);
            }
            return Err(format!("no desktop audio device named {name}"));
        }
        let default = devices
            .iter()
            .find(|d| d.is_default && d.kind == "monitor")
            .or_else(|| devices.iter().find(|d| d.is_default))
            .ok_or("no default desktop audio device")?;
        Ok(vec![default.id.parse().map_err(|_| "bad node id".to_string())?])
    }

    /// Open a capture on the selected node ids.
    pub fn open_source(device: Option<&str>, device_name: Option<&str>, sample_limit: Option<usize>) -> R<Box<dyn CaptureSource>> {
        let node_ids = resolve_nodes(device, device_name)?;
        let capture = DesktopCapture::open(&node_ids, sample_limit)?;
        Ok(Box::new(PipeWireSource { capture }))
    }

    struct PipeWireSource {
        capture: DesktopCapture,
    }

    impl CaptureSource for PipeWireSource {
        fn read(&self) -> Result<Vec<f32>, String> {
            self.capture.read()
        }
        fn frames_captured(&self) -> u64 {
            self.capture.frames_captured()
        }
        fn is_running(&self) -> bool {
            self.capture.is_running()
        }
        fn sample_rate(&self) -> u32 {
            self.capture.sample_rate()
        }
        fn channels(&self) -> u16 {
            self.capture.channels()
        }
        fn describe(&self) -> String {
            format!("pipewire desktop audio loopback @ {} Hz", self.capture.sample_rate())
        }
    }
}

#[cfg(windows)]
mod platform {
    use super::{CaptureSource, Device, R};
    use disc_os_ffi::capture_win::{WasapiLoopback, WasapiRenderDevice};

    /// List the active WASAPI render endpoints, default first.
    pub fn enumerate() -> R<Vec<Device>> {
        disc_os_ffi::capture_win::wasapi_render_devices()
            .map(|endpoints| endpoints.into_iter().map(from_endpoint).collect())
    }

    fn from_endpoint(endpoint: WasapiRenderDevice) -> Device {
        Device {
            id: endpoint.id,
            name: endpoint.name.clone(),
            description: endpoint.name,
            kind: "monitor".to_string(),
            application: None,
            process_id: None,
            sample_rate: 0,
            channels: 0,
            is_default: endpoint.is_default,
        }
    }

    /// Open a capture on the selected render endpoint. `device` is an endpoint
    /// id, `device_name` a display name, and neither follows the default device.
    pub fn open_source(device: Option<&str>, device_name: Option<&str>, _sample_limit: Option<usize>) -> R<Box<dyn CaptureSource>> {
        let id: String = match (device, device_name) {
            (Some(id), _) => id.to_string(),
            (None, Some(name)) => {
                let devices = enumerate()?;
                let found = devices
                    .iter()
                    .find(|d| d.name == name)
                    .ok_or_else(|| format!("no WASAPI render endpoint named {name}"))?;
                found.id.clone()
            }
            (None, None) => {
                return Ok(Box::new(WasapiSource {
                    loopback: WasapiLoopback::open().ok_or("no default WASAPI render endpoint")?,
                }));
            }
        };
        let loopback =
            WasapiLoopback::open_device(&id).ok_or(format!("no WASAPI render endpoint {id}"))?;
        Ok(Box::new(WasapiSource { loopback }))
    }

    /// Resample stereo 16-bit PCM to a new rate with linear interpolation.
    fn wasapi_resample(src: &[i16], src_rate: u32, dst_rate: u32) -> Vec<i16> {
        if src_rate == dst_rate || src.is_empty() {
            return src.to_vec();
        }
        let in_frames = src.len() / 2;
        let ratio = dst_rate as f64 / src_rate as f64;
        let out_frames = ((in_frames as f64) * ratio).round().max(0.0) as usize;
        let mut out = Vec::with_capacity(out_frames * 2);
        for frame in 0..out_frames {
            let position = frame as f64 / ratio;
            let base = (position.floor() as usize).min(in_frames.saturating_sub(1));
            let next = (base + 1).min(in_frames.saturating_sub(1));
            let frac = (position - base as f64) as f32;
            for channel in 0..2 {
                let a = src[base * 2 + channel] as f32;
                let b = src[next * 2 + channel] as f32;
                let value = a + (b - a) * frac;
                out.push(value.round().clamp(-32768.0, 32767.0) as i16);
            }
        }
        out
    }

    struct WasapiSource {
        loopback: WasapiLoopback,
    }

    // SAFETY: the session's capture worker thread exclusively owns the loopback
    // client and its COM interface pointers for the lifetime of the session.
    unsafe impl Send for WasapiSource {}

    impl CaptureSource for WasapiSource {
        fn read(&self) -> Result<Vec<f32>, String> {
            let pcm = self.loopback.read_stereo_48k_pcm(wasapi_resample);
            let mut out = Vec::with_capacity(pcm.len() / 2);
            for pair in pcm.chunks_exact(2) {
                out.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32768.0);
            }
            Ok(out)
        }
        fn frames_captured(&self) -> u64 {
            0
        }
        fn is_running(&self) -> bool {
            true
        }
        fn sample_rate(&self) -> u32 {
            48_000
        }
        fn channels(&self) -> u16 {
            2
        }
        fn describe(&self) -> String {
            "wasapi desktop audio loopback @ 48000 Hz".to_string()
        }
    }
}

/// List every capturable desktop audio source on this machine.
pub fn list_devices() -> R<Vec<Device>> {
    platform::enumerate()
}

/// Open a capture on the selected device. `device` is an id, `device_name` a
/// name, and neither follows the system default output.
pub fn open_source(
    device: Option<&str>,
    device_name: Option<&str>,
    sample_limit: Option<usize>,
) -> R<Box<dyn CaptureSource>> {
    platform::open_source(device, device_name, sample_limit)
}

/// Resample interleaved audio to a new rate with linear interpolation.
pub fn resample(samples: &[f32], from_rate: u32, to_rate: u32, channels: usize) -> Vec<f32> {
    if from_rate == to_rate || channels == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let in_frames = samples.len() / channels;
    let ratio = to_rate as f64 / from_rate as f64;
    let out_frames = ((in_frames as f64) * ratio).round().max(0.0) as usize;
    let mut out = Vec::with_capacity(out_frames * channels);
    for frame in 0..out_frames {
        let position = (frame as f64) / ratio;
        let base = (position.floor() as usize).min(in_frames.saturating_sub(1));
        let next = (base + 1).min(in_frames.saturating_sub(1));
        let frac = (position - base as f64) as f32;
        for channel in 0..channels {
            let a = samples[base * channels + channel];
            let b = samples[next * channels + channel];
            out.push(a + (b - a) * frac);
        }
    }
    out
}

/// Convert interleaved audio between channel layouts. A downmix averages the
/// source channels that map to each output channel; an upmix repeats the
/// nearest source channel.
pub fn convert_channels(samples: &[f32], from: usize, to: usize) -> Vec<f32> {
    if from == to || from == 0 || to == 0 || samples.is_empty() {
        return samples.to_vec();
    }
    let frames = samples.len() / from;
    let mut out = Vec::with_capacity(frames * to);
    for frame in 0..frames {
        let source = &samples[frame * from..(frame + 1) * from];
        for channel in 0..to {
            let start = (channel * from) / to;
            let end = (((channel + 1) * from) / to).max(start + 1).min(from);
            let sum: f32 = source[start..end].iter().sum();
            out.push(sum / (end - start) as f32);
        }
    }
    out
}

/// Convert interleaved audio to a target sample rate and channel layout.
pub fn convert(samples: &[f32], src_rate: u32, src_channels: usize, dst_rate: u32, dst_channels: usize) -> Vec<f32> {
    let resampled = resample(samples, src_rate, dst_rate, src_channels);
    convert_channels(&resampled, src_channels, dst_channels)
}

/// Shift interleaved audio by a sync offset. A positive offset delays the
/// audio by prepending silence; a negative offset advances it by cutting the
/// leading frames that would have played before the start of the mix.
pub fn apply_sync_offset(samples: &[f32], offset_ms: f64, rate: u32, channels: usize) -> Vec<f32> {
    if offset_ms == 0.0 || channels == 0 {
        return samples.to_vec();
    }
    let offset = ((offset_ms / 1_000.0) * rate as f64).round() as i64 * channels as i64;
    if offset >= 0 {
        let mut out = vec![0.0; offset as usize];
        out.extend_from_slice(samples);
        out
    } else {
        let cut = (-offset) as usize;
        samples.get(cut..).unwrap_or(&[]).to_vec()
    }
}

/// The settings of one desktop audio capture.
#[derive(Clone, Debug)]
pub struct CaptureRequest {
    /// The file the captured audio is written to.
    pub output: PathBuf,
    /// The sample rate of the written audio.
    pub sample_rate: u32,
    /// The channel count of the written audio.
    pub channels: u16,
    /// The written sample width: 16, 24 or 32 bits.
    pub bit_depth: u16,
    /// The sync offset applied to the audio, in milliseconds.
    pub sync_offset_ms: f64,
    /// The label the session registry shows.
    pub label: String,
}

impl CaptureRequest {
    fn from_input(input: &Value, output: PathBuf) -> R<Self> {
        let sample_rate = number(input, "sample_rate", NATIVE_SAMPLE_RATE as u64)?;
        let channels = number(input, "channels", NATIVE_CHANNELS as u64)?;
        let bit_depth = number(input, "bit_depth", 16u64)?;
        if sample_rate == 0 || !(8_000..=384_000).contains(&sample_rate) {
            return Err(format!("sample_rate must be between 8000 and 384000, found {sample_rate}"));
        }
        if !(1..=8).contains(&channels) {
            return Err(format!("channels must be between 1 and 8, found {channels}"));
        }
        if !matches!(bit_depth, 16 | 24 | 32) {
            return Err(format!("bit_depth must be 16, 24 or 32, found {bit_depth}"));
        }
        let sync_offset_ms = floating(input, "sync_offset_ms", 0.0)?;
        let label = text(input, "label")?.unwrap_or("desktop-audio").to_string();
        Ok(Self {
            output,
            sample_rate: sample_rate as u32,
            channels: channels as u16,
            bit_depth: bit_depth as u16,
            sync_offset_ms,
            label,
        })
    }
}

/// The outcome of one completed capture.
#[derive(Clone, Debug)]
pub struct CaptureReport {
    pub label: String,
    pub output: PathBuf,
    pub source: String,
    pub sample_rate: u32,
    pub channels: u16,
    pub bit_depth: u16,
    pub sync_offset_ms: f64,
    pub frames: u64,
    pub duration_ms: u64,
    pub peak: f32,
    pub bytes: u64,
    pub running: bool,
    pub error: Option<String>,
}

impl CaptureReport {
    fn to_json(&self) -> Value {
        json!({
            "label": self.label,
            "output": self.output.display().to_string(),
            "source": self.source,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "sync_offset_ms": self.sync_offset_ms,
            "frames": self.frames,
            "duration_ms": self.duration_ms,
            "peak": self.peak,
            "bytes": self.bytes,
            "running": self.running,
            "error": self.error,
        })
    }
}

/// Run a capture to completion against `source`, writing the converted audio
/// to `request.output`. The loop stops when the target frame count is reached,
/// when `stop` is set, or when a live source stalls past its duration grace.
pub fn capture_to_file(
    source: &dyn CaptureSource,
    request: &CaptureRequest,
    duration: Option<Duration>,
    stop: &AtomicBool,
) -> R<CaptureReport> {
    let started = Instant::now();
    let src_rate = source.sample_rate();
    let src_channels = source.channels() as usize;
    let dst_rate = request.sample_rate;
    let dst_channels = request.channels as usize;
    let target_frames = duration
        .map(|d| ((d.as_secs_f64() * dst_rate as f64).round() as usize).max(1))
        .unwrap_or(usize::MAX);
    let grace = duration.map(|d| d + Duration::from_secs(10));

    let mut samples: Vec<f32> = Vec::new();
    let mut peak = 0.0f32;
    loop {
        if stop.load(Ordering::Relaxed) {
            break;
        }
        if samples.len() / dst_channels.max(1) >= target_frames {
            break;
        }
        if let Some(limit) = grace {
            if started.elapsed() > limit {
                break;
            }
        }
        match source.read() {
            Ok(chunk) if !chunk.is_empty() => {
                let converted = convert(&chunk, src_rate, src_channels, dst_rate, dst_channels);
                for &sample in &converted {
                    peak = peak.max(sample.abs());
                }
                samples.extend_from_slice(&converted);
            }
            Ok(_) => std::thread::sleep(Duration::from_millis(10)),
            Err(error) => return Err(error),
        }
    }

    let shifted = apply_sync_offset(&samples, request.sync_offset_ms, dst_rate, dst_channels);
    let frames = (shifted.len() / dst_channels.max(1)) as u64;
    let bytes = write_wav(&request.output, &shifted, dst_rate, request.channels, request.bit_depth)?;
    Ok(CaptureReport {
        label: request.label.clone(),
        output: request.output.clone(),
        source: source.describe(),
        sample_rate: dst_rate,
        channels: request.channels,
        bit_depth: request.bit_depth,
        sync_offset_ms: request.sync_offset_ms,
        frames,
        duration_ms: (frames as u64 * 1_000) / dst_rate as u64,
        peak,
        bytes,
        running: false,
        error: None,
    })
}

/// Write interleaved 32-bit float audio to a WAV file.
pub fn write_wav(path: &Path, samples: &[f32], rate: u32, channels: u16, bit_depth: u16) -> R<u64> {
    let (format_tag, bytes_per_sample) = match bit_depth {
        16 => (1u16, 2usize),
        24 => (1u16, 3usize),
        32 => (3u16, 4usize),
        other => return Err(format!("bit_depth must be 16, 24 or 32, found {other}")),
    };
    let block_align = channels as usize * bytes_per_sample;
    let data_len = samples.len() * bytes_per_sample;

    let mut pcm = Vec::with_capacity(data_len);
    for &sample in samples {
        let clamped = sample.clamp(-1.0, 1.0);
        match bit_depth {
            16 => {
                let value = (clamped * 32_767.0).round() as i16;
                pcm.extend_from_slice(&value.to_le_bytes());
            }
            24 => {
                let value = (clamped * 8_388_607.0).round() as i32;
                pcm.push((value & 0xff) as u8);
                pcm.push(((value >> 8) & 0xff) as u8);
                pcm.push(((value >> 16) & 0xff) as u8);
            }
            _ => {
                pcm.extend_from_slice(&clamped.to_le_bytes());
            }
        }
    }

    let mut wav = Vec::with_capacity(pcm.len() + 44);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&((pcm.len() + 36) as u32).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes());
    wav.extend_from_slice(&format_tag.to_le_bytes());
    wav.extend_from_slice(&channels.to_le_bytes());
    wav.extend_from_slice(&rate.to_le_bytes());
    wav.extend_from_slice(&(rate * channels as u32 * bytes_per_sample as u32).to_le_bytes());
    wav.extend_from_slice(&(block_align as u16).to_le_bytes());
    wav.extend_from_slice(&bit_depth.to_le_bytes());
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
    wav.extend_from_slice(&pcm);

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| format!("{}: {e}", path.display()))?;
        }
    }
    std::fs::write(path, &wav).map_err(|e| format!("{}: {e}", path.display()))?;
    Ok(wav.len() as u64)
}

/// A deterministic desktop audio fixture that delivers a continuous tone.
///
/// It lets the capture engine be exercised offline and repeatably: the same
/// waveform is produced on every run, so a test can assert the exact captured
/// sample count, peak level and written file.
pub struct FixtureSource {
    buffer: Vec<f32>,
    rate: u32,
    channels: u16,
    position: AtomicUsize,
    captured_frames: std::sync::atomic::AtomicU64,
}

impl FixtureSource {
    /// Build a fixture that delivers `seconds` of a sine tone, looping forever.
    pub fn tone(seconds: f32, rate: u32, channels: u16, frequency: f32, amplitude: f32) -> Self {
        let frames = (rate as f32 * seconds).round().max(1.0) as usize;
        let mut buffer = Vec::with_capacity(frames * channels as usize);
        for frame in 0..frames {
            let t = frame as f32 / rate as f32;
            let value = (2.0 * std::f32::consts::PI * frequency * t).sin() * amplitude;
            for _ in 0..channels {
                buffer.push(value);
            }
        }
        Self {
            buffer,
            rate,
            channels,
            position: AtomicUsize::new(0),
            captured_frames: std::sync::atomic::AtomicU64::new(0),
        }
    }
}

impl CaptureSource for FixtureSource {
    fn read(&self) -> Result<Vec<f32>, String> {
        if self.buffer.is_empty() || self.channels == 0 {
            return Ok(Vec::new());
        }
        let channels = self.channels as usize;
        let mut out = Vec::with_capacity(CAPTURE_CHUNK_FRAMES * channels);
        for _ in 0..CAPTURE_CHUNK_FRAMES {
            let index = self.position.fetch_add(1, Ordering::Relaxed) % (self.buffer.len() / channels);
            out.extend_from_slice(&self.buffer[index * channels..(index + 1) * channels]);
        }
        self.captured_frames.fetch_add(CAPTURE_CHUNK_FRAMES as u64, Ordering::Relaxed);
        Ok(out)
    }
    fn frames_captured(&self) -> u64 {
        self.captured_frames.load(Ordering::Relaxed)
    }
    fn is_running(&self) -> bool {
        true
    }
    fn sample_rate(&self) -> u32 {
        self.rate
    }
    fn channels(&self) -> u16 {
        self.channels
    }
    fn describe(&self) -> String {
        format!("fixture tone @ {} Hz", self.rate)
    }
}

/// Build the mixer track settings for a desktop audio source.
pub fn desktop_track(name: &str, channels: usize) -> TrackSettings {
    TrackSettings {
        name: name.to_string(),
        channels,
        ..TrackSettings::default()
    }
}

/// Wrap captured interleaved audio as a mixer block.
pub fn capture_block(samples: &[f32], channels: usize) -> Result<Block, String> {
    Block::new(channels, samples.to_vec()).map_err(|error| format!("{error:?}"))
}

/// Add a desktop audio track to a mixer and return its index.
pub fn route_into_mixer(mixer: &mut Mixer, name: &str, channels: usize) -> Result<usize, String> {
    mixer.add_track(desktop_track(name, channels)).map_err(|error| format!("{error:?}"))
}

/// Mix a set of source blocks, with the desktop audio block first when present.
pub fn mix_sources(mixer: &mut Mixer, sources: &[Block]) -> Result<MixReport, String> {
    mixer.mix(sources).map_err(|error| format!("{error:?}"))
}

struct Session {
    label: String,
    source: String,
    output: PathBuf,
    stop: Arc<AtomicBool>,
    report: Arc<Mutex<Option<CaptureReport>>>,
    handle: Option<JoinHandle<()>>,
    started: Instant,
    running: bool,
}

fn sessions() -> &'static Mutex<BTreeMap<String, Arc<Mutex<Session>>>> {
    static SESSIONS: Mutex<BTreeMap<String, Arc<Mutex<Session>>>> = Mutex::new(BTreeMap::new());
    &SESSIONS
}

#[allow(clippy::too_many_arguments)]
fn start(
    label: String,
    request: CaptureRequest,
    device: Option<String>,
    device_name: Option<String>,
    duration: Option<Duration>,
) -> R<CaptureReport> {
    let source = open_source(device.as_deref(), device_name.as_deref(), Some(QUEUE_LIMIT_SAMPLES))?;
    let describe = source.describe();
    let stop = Arc::new(AtomicBool::new(false));
    let report: Arc<Mutex<Option<CaptureReport>>> = Arc::new(Mutex::new(None));
    let worker_source = source;
    let worker_stop = stop.clone();
    let worker_report = report.clone();
    let worker_request = request.clone();
    let worker_describe = describe.clone();
    let handle = std::thread::Builder::new()
        .name(format!("desktop-audio-{label}"))
        .spawn(move || {
            let result = capture_to_file(&*worker_source, &worker_request, duration, &worker_stop);
            let report = match result {
                Ok(report) => report,
                Err(error) => CaptureReport {
                    label: worker_request.label.clone(),
                    output: worker_request.output.clone(),
                    source: worker_describe,
                    sample_rate: worker_request.sample_rate,
                    channels: worker_request.channels,
                    bit_depth: worker_request.bit_depth,
                    sync_offset_ms: worker_request.sync_offset_ms,
                    frames: 0,
                    duration_ms: 0,
                    peak: 0.0,
                    bytes: 0,
                    running: false,
                    error: Some(error),
                },
            };
            *lock(&worker_report) = Some(report);
        })
        .map_err(|e| format!("desktop audio worker: {e}"))?;

    let session = Session {
        label: label.clone(),
        source: describe.clone(),
        output: request.output.clone(),
        stop,
        report,
        handle: Some(handle),
        started: Instant::now(),
        running: true,
    };
    lock(&sessions()).insert(label.clone(), Arc::new(Mutex::new(session)));
    Ok(CaptureReport {
        label,
        output: request.output,
        source: describe,
        sample_rate: request.sample_rate,
        channels: request.channels,
        bit_depth: request.bit_depth,
        sync_offset_ms: request.sync_offset_ms,
        frames: 0,
        duration_ms: 0,
        peak: 0.0,
        bytes: 0,
        running: true,
        error: None,
    })
}

fn stop_session(label: &str) -> R<CaptureReport> {
    let session = lock(&sessions())
        .get(label)
        .cloned()
        .ok_or_else(|| format!("no desktop audio session {label}"))?;
    let (handle, report) = {
        let mut guard = lock(&session);
        guard.running = false;
        guard.stop.store(true, Ordering::Relaxed);
        (guard.handle.take(), guard.report.clone())
    };
    if let Some(handle) = handle {
        let _ = handle.join();
    }
    let captured = lock(&report).take();
    lock(&sessions()).remove(label);
    captured.ok_or_else(|| format!("desktop audio session {label} produced no report"))
}

fn status(label: &str) -> R<Value> {
    let session = lock(&sessions())
        .get(label)
        .cloned()
        .ok_or_else(|| format!("no desktop audio session {label}"))?;
    let guard = lock(&session);
    let captured = lock(&guard.report).clone();
    Ok(json!({
        "label": guard.label,
        "source": guard.source,
        "output": guard.output.display().to_string(),
        "running": guard.running,
        "elapsed_ms": guard.started.elapsed().as_millis() as u64,
        "report": captured.map(|r| r.to_json()),
    }))
}

fn list_sessions() -> Vec<Value> {
    lock(&sessions())
        .values()
        .map(|session| {
            let guard = lock(session);
            json!({
                "label": guard.label,
                "source": guard.source,
                "output": guard.output.display().to_string(),
                "running": guard.running,
                "elapsed_ms": guard.started.elapsed().as_millis() as u64,
            })
        })
        .collect()
}

/// Run one desktop audio loopback operation.
///
/// Supported actions:
/// * `list` - every capturable desktop audio source.
/// * `start` - open a capture and record it in the background.
/// * `stop` - stop a running capture and return its report.
/// * `status` - the state of one or all sessions.
pub fn operation(input: &Value) -> R<Value> {
    match text(input, "action")?.unwrap_or("status") {
        "list" => {
            let devices = list_devices()?;
            Ok(json!({
                "devices": devices.iter().map(Device::to_json).collect::<Vec<_>>(),
                "count": devices.len(),
            }))
        }
        "start" => {
            let label = text(input, "label")?.unwrap_or("desktop-audio").to_string();
            let device = text(input, "device")?.map(str::to_string);
            let device_name = text(input, "device_name")?.map(str::to_string);
            let output = match text(input, "output")? {
                Some(value) => PathBuf::from(value),
                None => PathBuf::from(format!("desktop-audio-{label}.wav")),
            };
            let request = CaptureRequest::from_input(input, output)?;
            let duration = duration_ms(input, "duration_ms")?;
            Ok(start(label, request, device, device_name, duration)?.to_json())
        }
        "stop" => {
            let label = text(input, "label")?.unwrap_or("desktop-audio");
            Ok(stop_session(label)?.to_json())
        }
        "status" => match text(input, "label")? {
            Some(label) => status(label),
            None => Ok(json!({ "sessions": list_sessions() })),
        },
        other => Err(format!("unknown desktop audio action: {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::studio_audio_mixer::{BusSettings, Route};

    #[test]
    fn stereo_to_mono_averages_the_channels() {
        let stereo = [1.0f32, -1.0, 0.5, -0.5, 0.0, 1.0];
        let mono = convert_channels(&stereo, 2, 1);
        assert_eq!(mono, vec![0.0, 0.0, 0.5]);
    }

    #[test]
    fn mono_to_stereo_duplicates_the_channel() {
        let mono = [0.25f32, -0.75, 1.0];
        let stereo = convert_channels(&mono, 1, 2);
        assert_eq!(stereo, vec![0.25, 0.25, -0.75, -0.75, 1.0, 1.0]);
    }

    #[test]
    fn resample_changes_the_frame_count_by_the_rate_ratio() {
        let channels = 2;
        let samples = vec![0.0f32; 4_800 * channels];
        let resampled = resample(&samples, 48_000, 44_100, channels);
        let frames = resampled.len() / channels;
        assert!((frames as f64 - 4_800.0 * 44_100.0 / 48_000.0).abs() < 2.0);
    }

    #[test]
    fn a_positive_sync_offset_prepends_silence() {
        let samples = [1.0f32, 2.0];
        // 1000 ms at 1 Hz mono delays by one sample.
        let shifted = apply_sync_offset(&samples, 1_000.0, 1, 1);
        assert_eq!(shifted, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn a_negative_sync_offset_cuts_leading_frames() {
        let samples = [1.0f32, 2.0, 3.0, 4.0];
        // 1000 ms at 1 Hz mono advances by one sample.
        let shifted = apply_sync_offset(&samples, -1_000.0, 1, 1);
        assert_eq!(shifted, vec![2.0, 3.0, 4.0]);
    }

    #[test]
    fn the_wav_header_matches_the_sample_format() {
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-wav", "header");
        let path = dir.join("tone.wav");
        let samples = [0.0f32, 0.5, -0.5, 1.0];
        let bytes = write_wav(&path, &samples, 48_000, 2, 16).unwrap();
        let written = std::fs::read(&path).unwrap();
        assert_eq!(written.len(), bytes as usize);
        assert_eq!(&written[0..4], b"RIFF");
        assert_eq!(&written[8..12], b"WAVE");
        assert_eq!(&written[12..16], b"fmt ");
        // format tag 1 (PCM), 2 channels, 48000 Hz, 16 bit
        assert_eq!(u16::from_le_bytes([written[20], written[21]]), 1);
        assert_eq!(u16::from_le_bytes([written[22], written[23]]), 2);
        assert_eq!(u32::from_le_bytes([written[24], written[25], written[26], written[27]]), 48_000);
        assert_eq!(u16::from_le_bytes([written[34], written[35]]), 16);
        assert_eq!(&written[36..40], b"data");
    }

    #[test]
    fn a_fixture_capture_writes_the_expected_tone() {
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-capture", "fixture");
        let path = dir.join("capture.wav");
        let source = FixtureSource::tone(2.0, 48_000, 2, 440.0, 0.5);
        let request = CaptureRequest {
            output: path.clone(),
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            sync_offset_ms: 0.0,
            label: "fixture".to_string(),
        };
        let report = capture_to_file(&source, &request, Some(Duration::from_millis(500)), &AtomicBool::new(false)).unwrap();
        assert_eq!(report.frames, 24_000);
        assert!(report.peak > 0.49 && report.peak <= 0.5);
        assert!(path.exists());
        let written = std::fs::read(&path).unwrap();
        assert_eq!(&written[0..4], b"RIFF");
    }

    #[test]
    fn a_negative_sync_offset_shortens_the_capture() {
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-offset", "negative");
        let path = dir.join("capture.wav");
        let source = FixtureSource::tone(2.0, 48_000, 2, 440.0, 0.5);
        let request = CaptureRequest {
            output: path.clone(),
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            sync_offset_ms: -100.0,
            label: "offset".to_string(),
        };
        let report = capture_to_file(&source, &request, Some(Duration::from_millis(500)), &AtomicBool::new(false)).unwrap();
        // 24000 frames captured, minus the 100 ms (4800 frames) the offset advances.
        assert_eq!(report.frames, 24_000 - 4_800);
    }

    #[test]
    fn the_desktop_track_carries_the_channel_count() {
        let track = desktop_track("Desktop", 2);
        assert_eq!(track.name, "Desktop");
        assert_eq!(track.channels, 2);
        assert_eq!(track.sync_offset_ms, 0.0);
    }

    #[test]
    fn desktop_audio_routes_into_a_mixer_and_mixes() {
        let source = FixtureSource::tone(1.0, 48_000, 2, 440.0, 0.5);
        let dir = crate::media_pipeline::scratch_dir("desktop-audio-mixer", "route");
        let request = CaptureRequest {
            output: dir.join("capture.wav"),
            sample_rate: 48_000,
            channels: 2,
            bit_depth: 16,
            sync_offset_ms: 0.0,
            label: "mixer".to_string(),
        };
        let report = capture_to_file(&source, &request, Some(Duration::from_millis(100)), &AtomicBool::new(false)).unwrap();
        let captured = std::fs::read(&report.output).unwrap();
        // Strip the 44 byte WAV header and decode the 16 bit PCM back to float.
        let pcm = &captured[44..];
        let mut samples = Vec::with_capacity(pcm.len() / 2);
        for pair in pcm.chunks_exact(2) {
            samples.push(i16::from_le_bytes([pair[0], pair[1]]) as f32 / 32_767.0);
        }
        let mut mixer = Mixer::new(48_000);
        let bus = mixer
            .add_bus(BusSettings {
                name: "desktop".to_owned(),
                channels: 2,
                ..Default::default()
            })
            .unwrap();
        let index = route_into_mixer(&mut mixer, "Desktop", 2).unwrap();
        assert_eq!(index, 0);
        // An unrouted track contributes nothing to the mix, so the desktop
        // track needs a send to a bus before its audio can be mixed.
        let mut settings = mixer.track_settings(index).unwrap().clone();
        settings.routes.push(Route::post_fader(bus, 0.0));
        mixer.set_track_settings(index, settings).unwrap();
        let block = capture_block(&samples, 2).unwrap();
        let mixed = mix_sources(&mut mixer, &[block]).unwrap();
        assert!(mixed.output.peak() > 0.0);
    }

    #[test]
    fn an_unknown_action_is_rejected() {
        let error = operation(&json!({ "action": "nonsense" })).unwrap_err();
        assert!(error.contains("unknown desktop audio action"));
    }

    #[test]
    fn a_bit_depth_outside_the_supported_set_is_rejected() {
        let input = json!({ "action": "start", "output": "/tmp/x.wav", "bit_depth": 8 });
        let error = CaptureRequest::from_input(&input, PathBuf::from("/tmp/x.wav")).unwrap_err();
        assert!(error.contains("bit_depth"));
    }
}