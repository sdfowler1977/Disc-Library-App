//! Per-track audio monitoring output.
//!
//! A monitoring output routes the tracks an engineer is cueing to a real sound
//! device, the way a desk's headphone and monitor section does. Every track
//! carries one of three monitoring modes - off, monitor only, or monitor and
//! output - and the engine mixes the tracks that are monitored onto the
//! machine's real playback device, at a level the engineer sets, with the
//! latency and underrun behaviour a live cue needs.
//!
//! The module owns no settings of its own: the caller hands it a
//! [`MonitorConfig`] and it drives the device and renders the mix. That keeps
//! the whole module free of crate-internal references, so it compiles as part
//! of the product and stands alone under a white-box test harness alike.
//!
//! Two real outputs come out of it. [`render_monitor`] mixes the monitor bus
//! offline and writes a genuine wave file, byte for byte verifiable, which is
//! how the routing is proved without a sound card. The [`MonitorEngine`] opens
//! the real device through the platform PCM backend and writes live samples to
//! it, counting the frames the device accepted and the underruns it recovered
//! from.
//!
//! Nothing here reaches outside the process except the device itself and the
//! files it reads and writes: the samples are plain floating point over the
//! track sources, the wave codec is written here, and the device is driven
//! through the `disc_os_ffi` backends that resolve the system audio library at
//! run time.

use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, OnceLock};
use std::time::Instant;

use serde_json::{json, Value};

/// The result type this module reports in, matching the crate-wide convention.
type R<T> = Result<T, String>;

/// The amplitude a generated reference tone is written at, leaving headroom so
/// several monitored tones can be summed without the mix clipping before the
/// master level is applied.
const TONE_AMPLITUDE: f64 = 0.5;

/// The sample rate the monitor mix is rendered and played at when the caller
/// does not name one.
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;

/// The channel count the monitor bus carries when the caller does not name
/// one: stereo, the layout a monitoring device presents.
pub const DEFAULT_CHANNELS: u32 = 2;

/// The buffer latency the device is opened with when the caller does not name
/// one, in milliseconds.
pub const DEFAULT_BUFFER_MS: u32 = 40;

/// The length of the monitor mix a `start` plays as an audible confirmation,
/// in milliseconds, when the caller does not name one.
pub const DEFAULT_PLAYBACK_MS: u64 = 1_000;

/// The lowest monitoring level, in decibels, the engine accepts: silence.
pub const MIN_VOLUME_DB: f64 = -96.0;

/// The highest monitoring level, in decibels, the engine accepts: headroom
/// above full scale for a hot cue.
pub const MAX_VOLUME_DB: f64 = 24.0;

// ---------------------------------------------------------------------------
// The platform PCM backend
// ---------------------------------------------------------------------------

/// A real output device the machine publishes, decoupled from whichever
/// platform backend enumerated it.
#[derive(Clone, Debug)]
pub struct DeviceInfo {
    /// The identifier a stream is opened with.
    pub id: String,
    /// A human readable name.
    pub name: String,
    /// Whether this is the machine's default output device.
    pub is_default: bool,
}

/// The PCM output surface both platform backends present, so the engine holds
/// one box whatever operating system is underneath. The Send bound lets the
/// shared engine cell move a session between threads; the handle itself is
/// only touched while the cell's mutex is held.
pub trait PcmOutput: Send {
    /// Write interleaved signed sixteen bit samples, reporting the frames the
    /// device accepted.
    fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64>;
    /// Wait until every queued frame has been played.
    fn drain(&mut self) -> R<()>;
    /// Stop playback without waiting for the queue to empty.
    fn stop(&mut self) -> R<()>;
    /// The state the stream reports, as a plain word.
    fn state(&self) -> &'static str;
    /// The frames this stream has played since it was opened.
    fn frames_written(&self) -> u64;
    /// The underruns this stream has recovered from.
    fn underruns(&self) -> u64;
    /// The sample rate the stream runs at.
    fn sample_rate(&self) -> u32;
    /// The channel count the stream carries.
    fn channels(&self) -> u32;
    /// Whether the stream carries floating point samples.
    fn is_float(&self) -> bool;
}

#[cfg(target_os = "linux")]
impl PcmOutput for disc_os_ffi::pcm_output_linux::PcmStream {
    fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64> {
        self.write_i16_interleaved(samples)
    }
    fn drain(&mut self) -> R<()> {
        self.drain()
    }
    fn stop(&mut self) -> R<()> {
        self.stop()
    }
    fn state(&self) -> &'static str {
        self.state()
    }
    fn frames_written(&self) -> u64 {
        self.frames_written()
    }
    fn underruns(&self) -> u64 {
        self.underruns()
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate()
    }
    fn channels(&self) -> u32 {
        self.channels()
    }
    fn is_float(&self) -> bool {
        self.is_float()
    }
}

#[cfg(target_os = "windows")]
impl PcmOutput for disc_os_ffi::pcm_output_windows::PcmStream {
    fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64> {
        self.write_i16_interleaved(samples)
    }
    fn drain(&mut self) -> R<()> {
        self.drain()
    }
    fn stop(&mut self) -> R<()> {
        self.stop()
    }
    fn state(&self) -> &'static str {
        self.state()
    }
    fn frames_written(&self) -> u64 {
        self.frames_written()
    }
    fn underruns(&self) -> u64 {
        self.underruns()
    }
    fn sample_rate(&self) -> u32 {
        self.sample_rate()
    }
    fn channels(&self) -> u32 {
        self.channels()
    }
    fn is_float(&self) -> bool {
        self.is_float()
    }
}

/// Enumerate the real PCM output devices the machine publishes.
pub fn enumerate_devices() -> Vec<DeviceInfo> {
    enumerate_devices_impl()
        .into_iter()
        .map(|device| DeviceInfo {
            id: device.id,
            name: device.name,
            is_default: device.is_default,
        })
        .collect()
}

#[cfg(target_os = "linux")]
fn enumerate_devices_impl() -> Vec<disc_os_ffi::pcm_output_linux::Device> {
    disc_os_ffi::pcm_output_linux::enumerate()
}

#[cfg(target_os = "windows")]
fn enumerate_devices_impl() -> Vec<disc_os_ffi::pcm_output_windows::Device> {
    disc_os_ffi::pcm_output_windows::enumerate()
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn enumerate_devices_impl() -> Vec<NoBackendDevice> {
    Vec::new()
}

/// The empty device record a platform without a PCM backend reports.
#[cfg(not(any(target_os = "linux", target_os = "windows")))]
#[derive(Clone)]
struct NoBackendDevice {
    id: String,
    name: String,
    is_default: bool,
}

/// Open `device` for playback at `rate` over `channels` channels.
fn open_stream(device: &str, rate: u32, channels: u32, latency_ms: u32) -> R<Box<dyn PcmOutput>> {
    open_stream_impl(device, rate, channels, latency_ms)
}

#[cfg(target_os = "linux")]
fn open_stream_impl(
    device: &str,
    rate: u32,
    channels: u32,
    latency_ms: u32,
) -> R<Box<dyn PcmOutput>> {
    Ok(Box::new(disc_os_ffi::pcm_output_linux::PcmStream::open(
        device, rate, channels, latency_ms,
    )?))
}

#[cfg(target_os = "windows")]
fn open_stream_impl(
    device: &str,
    rate: u32,
    channels: u32,
    latency_ms: u32,
) -> R<Box<dyn PcmOutput>> {
    Ok(Box::new(disc_os_ffi::pcm_output_windows::PcmStream::open(
        device, rate, channels, latency_ms,
    )?))
}

#[cfg(not(any(target_os = "linux", target_os = "windows")))]
fn open_stream_impl(
    device: &str,
    rate: u32,
    channels: u32,
    latency_ms: u32,
) -> R<Box<dyn PcmOutput>> {
    let _ = (device, rate, channels, latency_ms);
    Err("This platform publishes no PCM output backend".into())
}

// ---------------------------------------------------------------------------
// The monitoring model
// ---------------------------------------------------------------------------

/// The monitoring mode one track is routed under.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MonitorMode {
    /// The track is neither cued to the monitor device nor excluded from the
    /// program; it follows the normal program path only.
    #[default]
    Off,
    /// The track is cued to the monitor device and kept out of the program.
    MonitorOnly,
    /// The track is cued to the monitor device and carried in the program.
    MonitorAndOutput,
}

impl MonitorMode {
    /// Read a monitoring mode from its plain word, tolerating case and the
    /// hyphen or space a label might use.
    pub fn parse(text: &str) -> Option<Self> {
        let normalised = text.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match normalised.as_str() {
            "off" | "monitor_off" => Some(Self::Off),
            "monitor_only" | "monitor" | "cue" => Some(Self::MonitorOnly),
            "monitor_and_output" | "monitor_and_out" | "monitor_output" => {
                Some(Self::MonitorAndOutput)
            }
            _ => None,
        }
    }

    /// The plain word this mode is written as.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::MonitorOnly => "monitor_only",
            Self::MonitorAndOutput => "monitor_and_output",
        }
    }

    /// Whether this track is cued to the monitor device.
    pub fn is_monitored(self) -> bool {
        !matches!(self, Self::Off)
    }

    /// Whether this track is carried in the program (the recording and
    /// streaming path).
    pub fn is_program(self) -> bool {
        !matches!(self, Self::MonitorOnly)
    }
}

/// The signal one track contributes to a mix.
#[derive(Clone, Debug)]
pub enum TrackSource {
    /// Nothing: the track is silent.
    Silence,
    /// A generated sine tone at a fixed frequency, in hertz.
    Tone { frequency_hz: f64 },
    /// A real wave file read from disk.
    File { path: PathBuf },
}

/// One track's monitoring configuration.
#[derive(Clone, Debug)]
pub struct TrackConfig {
    /// The track this configuration belongs to.
    pub track: u64,
    /// The monitoring mode the track is routed under.
    pub mode: MonitorMode,
    /// The track's level trim, in decibels.
    pub gain_db: f64,
    /// Whether the track is muted.
    pub muted: bool,
    /// The signal the track contributes when it is rendered.
    pub source: TrackSource,
}

/// The whole monitoring setup the engine runs under.
#[derive(Clone, Debug)]
pub struct MonitorConfig {
    /// The output device the monitor mix is routed to.
    pub device: String,
    /// The sample rate the monitor mix is rendered and played at.
    pub sample_rate: u32,
    /// The channel count the monitor bus carries.
    pub channels: u32,
    /// The buffer latency the device is opened with, in milliseconds.
    pub buffer_ms: u32,
    /// The master monitoring level, in decibels.
    pub volume_db: f64,
    /// Whether the master monitoring output is muted.
    pub muted: bool,
    /// The mode a track is given when its own configuration names none.
    pub default_mode: MonitorMode,
    /// The per-track monitoring configuration.
    pub tracks: Vec<TrackConfig>,
}

impl Default for MonitorConfig {
    fn default() -> Self {
        Self {
            device: "default".into(),
            sample_rate: DEFAULT_SAMPLE_RATE,
            channels: DEFAULT_CHANNELS,
            buffer_ms: DEFAULT_BUFFER_MS,
            volume_db: 0.0,
            muted: false,
            default_mode: MonitorMode::Off,
            tracks: Vec::new(),
        }
    }
}

/// Which mix a render produces.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Bus {
    /// The monitor mix the engineer hears: the tracks that are monitored.
    Monitor,
    /// The program mix the recorder takes: the tracks that are not monitor
    /// only.
    Program,
}

impl Bus {
    /// Read a bus from its plain word.
    pub fn parse(text: &str) -> Option<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "monitor" | "monitor_bus" | "cue" => Some(Self::Monitor),
            "program" | "program_bus" | "output" | "recording" => Some(Self::Program),
            _ => None,
        }
    }

    /// The plain word this bus is written as.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Monitor => "monitor",
            Self::Program => "program",
        }
    }
}

// ---------------------------------------------------------------------------
// The wave codec
// ---------------------------------------------------------------------------

/// A real wave file's samples: signed sixteen bit little endian PCM.
#[derive(Clone, Debug)]
pub struct WavePcm16 {
    /// The sample rate the samples run at.
    pub sample_rate: u32,
    /// The channel count the samples are interleaved over.
    pub channels: u32,
    /// The interleaved samples.
    pub samples: Vec<i16>,
}

/// Read a real wave file as signed sixteen bit PCM.
pub fn read_wave_pcm16(path: &Path) -> R<WavePcm16> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    let mut reader = std::io::Cursor::new(bytes.as_slice());
    let mut header = [0u8; 12];
    read_exact(&mut reader, &mut header)?;
    if &header[0..4] != b"RIFF" || &header[8..12] != b"WAVE" {
        return Err("The file is not a wave file".into());
    }
    let mut format: Option<(u16, u32, u32, u16)> = None;
    let mut sound: Option<Vec<u8>> = None;
    loop {
        let mut chunk = [0u8; 8];
        if reader.read_exact(&mut chunk).is_err() {
            break;
        }
        let name = [chunk[0], chunk[1], chunk[2], chunk[3]];
        let size = u32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]) as usize;
        let mut body = vec![0u8; size];
        read_exact(&mut reader, &mut body)?;
        match &name {
            b"fmt " => format = Some(parse_wave_format(&body)?),
            b"data" => sound = Some(body),
            _ => {}
        }
        if size % 2 == 1 {
            let mut pad = [0u8; 1];
            let _ = reader.read_exact(&mut pad);
        }
    }
    let (code, channels, rate, bits) = format.ok_or("The wave file carries no format")?;
    if code != 1 {
        return Err(format!(
            "The wave file holds encoding {code}; the monitor reads signed PCM only"
        ));
    }
    if bits != 16 {
        return Err(format!("The wave file holds {bits}-bit samples; the monitor reads 16-bit"));
    }
    let body = sound.ok_or("The wave file carries no sound")?;
    if channels == 0 {
        return Err("The wave file carries no channels".into());
    }
    let frames = body.len() / (2 * channels as usize);
    let mut samples = vec![0i16; frames * channels as usize];
    for index in 0..samples.len() {
        samples[index] = i16::from_le_bytes([body[index * 2], body[index * 2 + 1]]);
    }
    Ok(WavePcm16 {
        sample_rate: rate,
        channels,
        samples,
    })
}

fn read_exact(reader: &mut impl std::io::Read, buffer: &mut [u8]) -> R<()> {
    reader
        .read_exact(buffer)
        .map_err(|error| format!("The wave file is truncated: {error}"))
}

fn parse_wave_format(body: &[u8]) -> R<(u16, u32, u32, u16)> {
    if body.len() < 16 {
        return Err("The format chunk is too short".into());
    }
    let code = u16::from_le_bytes([body[0], body[1]]);
    let channels = u16::from_le_bytes([body[2], body[3]]) as u32;
    let rate = u32::from_le_bytes([body[4], body[5], body[6], body[7]]);
    let bits = u16::from_le_bytes([body[14], body[15]]);
    Ok((code, channels, rate, bits))
}

/// Write a real wave file as signed sixteen bit PCM.
pub fn write_wave_pcm16(path: &Path, wave: &WavePcm16, overwrite: bool) -> R<()> {
    if path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
        == false
    {
        return Err("Wave output requires a .wav destination".into());
    }
    if path
        .components()
        .any(|component| component == std::path::Component::ParentDir)
    {
        return Err(format!(
            "The audio monitor output {} climbs above its own directory",
            path.display()
        ));
    }
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Ok(meta) if !overwrite => {
            let target = if meta.file_type().is_symlink() {
                "a symlink"
            } else {
                "a file"
            };
            return Err(format!(
                "The audio monitor output {} is already {target}; pass overwrite to replace it",
                path.display()
            ));
        }
        Ok(_) => {}
        Err(error) => return Err(format!("{}: {error}", path.display())),
    }
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("{}: {error}", parent.display()))?;
        }
    }
    let channels = wave.channels.max(1) as u16;
    let stride = 2u16;
    // The data chunk counts bytes, and every sample is two of them; declaring
    // the sample count instead would leave the reader half a file short.
    let body_len = (wave.samples.len() * 2) as u32;
    let byte_rate = wave.sample_rate.saturating_mul(u32::from(channels)) * u32::from(stride);
    let block_align = channels * stride;
    let mut out = Vec::with_capacity(44 + body_len as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + body_len).to_le_bytes());
    out.extend_from_slice(b"WAVE");
    out.extend_from_slice(b"fmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes());
    out.extend_from_slice(&channels.to_le_bytes());
    out.extend_from_slice(&wave.sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&block_align.to_le_bytes());
    out.extend_from_slice(&16u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&body_len.to_le_bytes());
    for sample in &wave.samples {
        out.extend_from_slice(&sample.to_le_bytes());
    }
    if overwrite {
        return std::fs::write(path, &out).map_err(|error| format!("{}: {error}", path.display()));
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("{}: {error}", path.display()))?;
    std::io::Write::write_all(&mut file, &out)
        .map_err(|error| format!("{}: {error}", path.display()))
}

// ---------------------------------------------------------------------------
// The mix
// ---------------------------------------------------------------------------

/// What one track contributed to a render, reported back for verification.
#[derive(Clone, Debug)]
pub struct TrackReceipt {
    /// The track this receipt belongs to.
    pub track: u64,
    /// The monitoring mode the track was routed under.
    pub mode: MonitorMode,
    /// Whether the track contributed to this bus.
    pub contributing: bool,
    /// The true peak the track reached in this mix, as a linear amplitude.
    pub peak: f64,
}

/// Materialise one track's source as `frames` interleaved samples at the
/// target rate and channel count, as floating point in the range -1..1.
fn materialize_source(
    source: &TrackSource,
    sample_rate: u32,
    channels: u32,
    frames: usize,
) -> R<Vec<f64>> {
    let channel_count = channels.max(1) as usize;
    match source {
        TrackSource::Silence => Ok(vec![0.0; frames * channel_count]),
        TrackSource::Tone { frequency_hz } => {
            if !frequency_hz.is_finite() || *frequency_hz <= 0.0 {
                return Err(format!("The reference tone names no frequency: {frequency_hz}"));
            }
            let mut out = vec![0.0; frames * channel_count];
            let step = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate as f64;
            for frame in 0..frames {
                let value = (step * frame as f64).sin() * TONE_AMPLITUDE;
                for channel in 0..channel_count {
                    out[frame * channel_count + channel] = value;
                }
            }
            Ok(out)
        }
        TrackSource::File { path } => {
            let wave = read_wave_pcm16(path)?;
            Ok(resample_fold(&wave, sample_rate, channels, frames))
        }
    }
}

/// Fold a read wave file onto the monitor bus: average it to mono, resample it
/// linearly to the target rate, duplicate it to the target channel count, and
/// loop or truncate it to the requested length. The result is deterministic,
/// so the same file always renders the same samples.
fn resample_fold(wave: &WavePcm16, target_rate: u32, target_channels: u32, frames: usize) -> Vec<f64> {
    let channel_count = target_channels.max(1) as usize;
    let source_channels = wave.channels.max(1) as usize;
    let source_frames = wave.samples.len() / source_channels;
    let mono: Vec<f64> = (0..source_frames)
        .map(|frame| {
            let mut sum = 0.0;
            for channel in 0..source_channels {
                sum += f64::from(wave.samples[frame * source_channels + channel]) / 32768.0;
            }
            sum / source_channels as f64
        })
        .collect();
    let mut out = vec![0.0; frames * channel_count];
    if mono.is_empty() {
        return out;
    }
    let ratio = wave.sample_rate as f64 / target_rate.max(1) as f64;
    let source_len = mono.len();
    for frame in 0..frames {
        let position = frame as f64 * ratio;
        let index = (position.floor() as usize) % source_len;
        let next = (index + 1) % source_len;
        let fraction = position - position.floor();
        let value = mono[index] + (mono[next] - mono[index]) * fraction;
        for channel in 0..channel_count {
            out[frame * channel_count + channel] = value;
        }
    }
    out
}

/// Render the requested bus: every track that contributes is materialised,
/// trimmed by its own gain, and summed. The master level is applied to the
/// monitor bus only, the way a cue fader leaves the program untouched.
fn render_mix(
    config: &MonitorConfig,
    bus: Bus,
    sample_rate: u32,
    channels: u32,
    frames: usize,
) -> R<(Vec<f64>, Vec<TrackReceipt>)> {
    let channel_count = channels.max(1) as usize;
    let mut mix = vec![0.0; frames * channel_count];
    let mut receipts = Vec::with_capacity(config.tracks.len());
    for track in &config.tracks {
        let contributes = !track.muted
            && match bus {
                Bus::Monitor => track.mode.is_monitored(),
                Bus::Program => track.mode.is_program(),
            };
        let mut peak: f64 = 0.0;
        if contributes {
            let source = materialize_source(&track.source, sample_rate, channels, frames)?;
            let gain = 10f64.powf(track.gain_db / 20.0);
            for (index, value) in source.iter().enumerate() {
                let scaled = value * gain;
                mix[index] += scaled;
                peak = peak.max(scaled.abs());
            }
        }
        receipts.push(TrackReceipt {
            track: track.track,
            mode: track.mode,
            contributing: contributes,
            peak,
        });
    }
    apply_master(&mut mix, config, bus);
    Ok((mix, receipts))
}

/// Apply the master monitoring level and mute to a rendered mix. The master
/// touches the monitor bus only; the program is recorded at the levels the
/// tracks carry.
fn apply_master(mix: &mut [f64], config: &MonitorConfig, bus: Bus) {
    if bus != Bus::Monitor {
        return;
    }
    if config.muted {
        mix.iter_mut().for_each(|value| *value = 0.0);
        return;
    }
    if config.volume_db != 0.0 {
        let gain = 10f64.powf(config.volume_db / 20.0);
        mix.iter_mut().for_each(|value| *value *= gain);
    }
}

/// Convert a floating point mix to signed sixteen bit samples, hard clipping
/// at full scale and rounding deterministically.
fn to_i16(mix: &[f64]) -> Vec<i16> {
    mix.iter()
        .map(|value| {
            let scaled = value * 32767.0;
            scaled.clamp(-32768.0, 32767.0).round() as i16
        })
        .collect()
}

/// The outcome of an offline render, for the caller to write or play.
struct Rendered {
    samples: Vec<i16>,
    receipts: Vec<TrackReceipt>,
    frames: usize,
}

/// Render a bus offline into samples, without touching a device or a file.
fn render(config: &MonitorConfig, bus: Bus, duration_ms: u64) -> R<Rendered> {
    let sample_rate = config.sample_rate.max(1);
    let channels = config.channels.max(1);
    let frames = (u64::from(sample_rate) * duration_ms.max(1) / 1000) as usize;
    let (mix, receipts) = render_mix(config, bus, sample_rate, channels, frames)?;
    Ok(Rendered {
        samples: to_i16(&mix),
        receipts,
        frames,
    })
}

/// Mix the monitor bus offline and write it to a real wave file, then read the
/// file back to prove the bytes landed. This is the routing proof that needs
/// no sound card.
pub fn render_monitor(
    config: &MonitorConfig,
    bus: Bus,
    output: &Path,
    duration_ms: u64,
    overwrite: bool,
) -> R<Value> {
    let rendered = render(config, bus, duration_ms)?;
    let wave = WavePcm16 {
        sample_rate: config.sample_rate.max(1),
        channels: config.channels.max(1),
        samples: rendered.samples.clone(),
    };
    write_wave_pcm16(output, &wave, overwrite)?;
    // Read the file back so the receipt reports the bytes that are on disk,
    // not the buffer that was handed to the writer.
    let read_back = read_wave_pcm16(output)?;
    let verified = read_back.samples.len() == rendered.samples.len()
        && read_back.sample_rate == wave.sample_rate
        && read_back.channels == wave.channels;
    let bytes = std::fs::metadata(output)
        .map_err(|error| format!("{}: {error}", output.display()))?
        .len();
    let tracks = rendered
        .receipts
        .iter()
        .map(|receipt| {
            json!({
                "track": receipt.track,
                "mode": receipt.mode.as_str(),
                "contributing": receipt.contributing,
                "peak": receipt.peak,
                "peak_db": if receipt.peak > 0.0 {
                    20.0 * receipt.peak.log10()
                } else {
                    f64::NEG_INFINITY
                },
            })
        })
        .collect::<Vec<_>>();
    Ok(json!({
        "action": "render_monitor",
        "output": output.display().to_string(),
        "bus": bus.as_str(),
        "frames": rendered.frames,
        "duration_ms": duration_ms.max(1),
        "sample_rate": wave.sample_rate,
        "channels": wave.channels,
        "bytes": bytes,
        "verified": verified,
        "master_volume_db": config.volume_db,
        "master_muted": config.muted,
        "tracks": tracks,
    }))
}

// ---------------------------------------------------------------------------
// The live engine
// ---------------------------------------------------------------------------

/// A live monitoring session: one real device stream carrying the monitor mix.
pub struct MonitorEngine {
    config: MonitorConfig,
    stream: Option<Box<dyn PcmOutput>>,
    running: bool,
    started_at: Option<Instant>,
}

impl MonitorEngine {
    /// A stopped engine holding a configuration, with no device open.
    pub fn new(config: MonitorConfig) -> Self {
        Self {
            config,
            stream: None,
            running: false,
            started_at: None,
        }
    }

    /// Whether the device is open and carrying the monitor mix.
    pub fn running(&self) -> bool {
        self.running
    }

    /// Open the real device, render the current monitor mix, and play it as an
    /// audible confirmation that the routing works. The stream stays open for
    /// continued monitoring.
    pub fn start(&mut self, duration_ms: u64) -> R<Value> {
        if self.running {
            return Err("Monitoring is already running".into());
        }
        let device = normalise_device(&self.config.device);
        let stream = open_stream(
            device,
            self.config.sample_rate.max(1),
            self.config.channels.max(1),
            self.config.buffer_ms.max(1),
        )?;
        self.stream = Some(stream);
        self.running = true;
        self.started_at = Some(Instant::now());
        let rendered = render(&self.config, Bus::Monitor, duration_ms)?;
        self.write_monitor(&rendered.samples)?;
        Ok(self.status())
    }

    /// Write interleaved monitor-bus samples to the open device, counting the
    /// frames it accepted and the underruns it recovered from. This is the live
    /// feed a capture or preview path drives.
    pub fn write_monitor(&mut self, samples: &[i16]) -> R<u64> {
        let stream = self
            .stream
            .as_mut()
            .ok_or("The monitoring device is not open")?;
        if samples.is_empty() {
            return Ok(0);
        }
        stream.write_i16_interleaved(samples)
    }

    /// Drain the open device, close it, and report what it played.
    pub fn stop(&mut self) -> Value {
        let mut receipt = self.status();
        if let Some(mut stream) = self.stream.take() {
            let _ = stream.drain();
            let _ = stream.stop();
        }
        self.running = false;
        receipt["running"] = json!(false);
        receipt["state"] = json!("stopped");
        receipt
    }

    /// The live status: the device, the level, the per-track routing, and the
    /// frames and underruns the device has reported.
    pub fn status(&self) -> Value {
        let (frames_written, underruns, state, sample_rate, channels, is_float) =
            match self.stream.as_ref() {
                Some(stream) => (
                    stream.frames_written(),
                    stream.underruns(),
                    stream.state(),
                    stream.sample_rate(),
                    stream.channels(),
                    stream.is_float(),
                ),
                None => (0, 0, "closed", self.config.sample_rate, self.config.channels, false),
            };
        let elapsed_ms = self
            .started_at
            .map(|start| start.elapsed().as_millis() as u64)
            .unwrap_or(0);
        json!({
            "action": "status",
            "running": self.running,
            "live": self.stream.is_some(),
            "device": self.config.device,
            "sample_rate": sample_rate,
            "channels": channels,
            "buffer_ms": self.config.buffer_ms,
            "volume_db": self.config.volume_db,
            "muted": self.config.muted,
            "default_mode": self.config.default_mode.as_str(),
            "sample_format": if is_float { "float32" } else { "pcm_s16" },
            "state": state,
            "frames_written": frames_written,
            "underruns": underruns,
            "elapsed_ms": elapsed_ms,
            "tracks": tracks_json(&self.config.tracks),
        })
    }
}

/// Map the plain-word device the settings carry onto the backend's name.
fn normalise_device(device: &str) -> &str {
    let trimmed = device.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("default") {
        "default"
    } else {
        trimmed
    }
}

/// The per-track routing as JSON, for a receipt. The source rides along so a
/// receipt can be persisted and replayed unchanged.
fn tracks_json(tracks: &[TrackConfig]) -> Vec<Value> {
    tracks
        .iter()
        .map(|track| {
            let source = match &track.source {
                TrackSource::Silence => json!({"silence": true}),
                TrackSource::Tone { frequency_hz } => json!({"tone_hz": frequency_hz}),
                TrackSource::File { path } => json!({"file": path.to_string_lossy()}),
            };
            json!({
                "track": track.track,
                "mode": track.mode.as_str(),
                "gain_db": track.gain_db,
                "muted": track.muted,
                "source": source,
            })
        })
        .collect()
}

/// The process-wide live session, so `--serve` and the GUI keep one monitor
/// open across calls.
fn live_cell() -> &'static Mutex<Option<MonitorEngine>> {
    static LIVE: OnceLock<Mutex<Option<MonitorEngine>>> = OnceLock::new();
    LIVE.get_or_init(|| Mutex::new(None))
}

fn lock_live() -> std::sync::MutexGuard<'static, Option<MonitorEngine>> {
    live_cell().lock().unwrap_or_else(|error| error.into_inner())
}

// ---------------------------------------------------------------------------
// Strict input handling
// ---------------------------------------------------------------------------

fn object_field<'a>(input: &'a Value, name: &str) -> R<&'a Value> {
    input
        .get(name)
        .filter(|value| !value.is_null())
        .ok_or_else(|| format!("The audio monitor names no {name}"))
}

fn optional_text(input: &Value, name: &str) -> R<Option<String>> {
    match input.get(name) {
        None | Some(Value::Null) => Ok(None),
        Some(value) => value
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .map(str::to_owned)
            .map(Some)
            .ok_or_else(|| format!("The audio monitor {name} must be text")),
    }
}

fn required_text(input: &Value, name: &str) -> R<String> {
    optional_text(input, name)?
        .ok_or_else(|| format!("The audio monitor names no {name}"))
}

fn optional_u64(input: &Value, name: &str, default: u64) -> R<u64> {
    match input.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_u64()
            .ok_or_else(|| format!("The audio monitor {name} must be a whole number")),
    }
}

fn optional_f64(input: &Value, name: &str, default: f64) -> R<f64> {
    match input.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_f64()
            .filter(|number| number.is_finite())
            .ok_or_else(|| format!("The audio monitor {name} must be a number")),
    }
}

fn optional_bool(input: &Value, name: &str, default: bool) -> R<bool> {
    match input.get(name) {
        None | Some(Value::Null) => Ok(default),
        Some(value) => value
            .as_bool()
            .ok_or_else(|| format!("The audio monitor {name} must be true or false")),
    }
}

fn check_volume_db(name: &str, value: f64) -> R<f64> {
    if !value.is_finite() || value < MIN_VOLUME_DB || value > MAX_VOLUME_DB {
        return Err(format!(
            "The audio monitor {name} must sit between {MIN_VOLUME_DB} and {MAX_VOLUME_DB} dB"
        ));
    }
    Ok(value)
}

/// Read the monitoring configuration the input carries, applying the documented
/// defaults and refusing a field that is present but malformed.
fn parse_config(input: &Value) -> R<MonitorConfig> {
    let mut config = MonitorConfig::default();
    if let Some(device) = optional_text(input, "device")? {
        config.device = device;
    }
    config.sample_rate = optional_u64(input, "sample_rate", u64::from(DEFAULT_SAMPLE_RATE))?
        .try_into()
        .map_err(|_| "The audio monitor sample rate is out of range")?;
    if !(8_000..=192_000).contains(&config.sample_rate) {
        return Err("The audio monitor sample rate must sit between 8000 and 192000".into());
    }
    config.channels = optional_u64(input, "channels", u64::from(DEFAULT_CHANNELS))?
        .try_into()
        .map_err(|_| "The audio monitor channel count is out of range")?;
    if !(1..=8).contains(&config.channels) {
        return Err("The audio monitor channel count must sit between 1 and 8".into());
    }
    config.buffer_ms = optional_u64(input, "buffer_ms", u64::from(DEFAULT_BUFFER_MS))?
        .try_into()
        .map_err(|_| "The audio monitor buffer is out of range")?;
    if !(1..=4_000).contains(&config.buffer_ms) {
        return Err("The audio monitor buffer must sit between 1 and 4000 milliseconds".into());
    }
    config.volume_db = check_volume_db(
        "monitor volume",
        optional_f64(input, "volume_db", config.volume_db)?,
    )?;
    config.muted = optional_bool(input, "muted", config.muted)?;
    if let Some(mode) = optional_text(input, "default_mode")? {
        config.default_mode = MonitorMode::parse(&mode)
            .ok_or_else(|| format!("The audio monitor default mode {mode:?} is not recognised"))?;
    }
    config.tracks = parse_tracks(input.get("tracks"), config.default_mode)?;
    Ok(config)
}

/// Read the per-track routing table, refusing a malformed entry.
fn parse_tracks(value: Option<&Value>, default_mode: MonitorMode) -> R<Vec<TrackConfig>> {
    let Some(Value::Array(entries)) = value else {
        return Ok(Vec::new());
    };
    let mut tracks = Vec::with_capacity(entries.len());
    let mut seen = std::collections::BTreeSet::new();
    for (index, entry) in entries.iter().enumerate() {
        let Some(object) = entry.as_object() else {
            return Err(format!("Audio monitor track {index} is not an object"));
        };
        let track = object
            .get("track")
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("Audio monitor track {index} names no track number"))?;
        if !seen.insert(track) {
            return Err(format!("Audio monitor track {track} is configured twice"));
        }
        let mode = match object.get("mode") {
            None | Some(Value::Null) => default_mode,
            Some(value) => {
                let text = value
                    .as_str()
                    .ok_or_else(|| format!("Audio monitor track {track} mode must be text"))?;
                MonitorMode::parse(text)
                    .ok_or_else(|| format!("Audio monitor track {track} mode {text:?} is not recognised"))?
            }
        };
        let gain_db = match object.get("gain_db") {
            None | Some(Value::Null) => 0.0,
            Some(value) => {
                let gain = value
                    .as_f64()
                    .filter(|number| number.is_finite())
                    .ok_or_else(|| format!("Audio monitor track {track} gain must be a number"))?;
                if gain < MIN_VOLUME_DB || gain > MAX_VOLUME_DB {
                    return Err(format!(
                        "Audio monitor track {track} gain must sit between {MIN_VOLUME_DB} and {MAX_VOLUME_DB} dB"
                    ));
                }
                gain
            }
        };
        let muted = match object.get("muted") {
            None | Some(Value::Null) => false,
            Some(value) => value
                .as_bool()
                .ok_or_else(|| format!("Audio monitor track {track} muted must be true or false"))?,
        };
        let source = parse_source(track, object.get("source"))?;
        tracks.push(TrackConfig {
            track,
            mode,
            gain_db,
            muted,
            source,
        });
    }
    tracks.sort_by_key(|track| track.track);
    Ok(tracks)
}

/// Read one track's source, defaulting to silence when it names none.
fn parse_source(track: u64, value: Option<&Value>) -> R<TrackSource> {
    let Some(source) = value else {
        return Ok(TrackSource::Silence);
    };
    let Some(object) = source.as_object() else {
        return Err(format!("Audio monitor track {track} source must be an object"));
    };
    if let Some(frequency) = object.get("tone_hz") {
        let hertz = frequency
            .as_f64()
            .filter(|number| number.is_finite() && *number > 0.0)
            .ok_or_else(|| format!("Audio monitor track {track} tone must be a positive frequency"))?;
        return Ok(TrackSource::Tone { frequency_hz: hertz });
    }
    if let Some(path) = object.get("file") {
        let text = path
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .ok_or_else(|| format!("Audio monitor track {track} file must be a path"))?;
        return Ok(TrackSource::File {
            path: PathBuf::from(text),
        });
    }
    if object.get("silence").and_then(Value::as_bool).unwrap_or(false) || object.is_empty() {
        return Ok(TrackSource::Silence);
    }
    Err(format!(
        "Audio monitor track {track} source names neither a tone, a file, nor silence"
    ))
}

// ---------------------------------------------------------------------------
// The operation surface
// ---------------------------------------------------------------------------

/// The actions this operation answers, in the order the panel lists them.
pub const ACTIONS: [&str; 7] = [
    "devices",
    "start",
    "stop",
    "set_track_mode",
    "set_volume",
    "status",
    "render_monitor",
];

/// Run one audio monitor action against the input the caller assembled. The
/// configuration is read from the input; the live session is kept in the
/// process-wide cell so `--serve` and the GUI carry one monitor across calls.
pub fn operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!("The audio monitor action {action:?} is not recognised"));
    }
    let config = parse_config(input)?;
    match action {
        "devices" => Ok(devices_receipt()),
        "start" => {
            let duration_ms = optional_u64(input, "duration_ms", DEFAULT_PLAYBACK_MS)?;
            if !(10..=60_000).contains(&duration_ms) {
                return Err("The audio monitor playback must sit between 10 and 60000 milliseconds".into());
            }
            let mut cell = lock_live();
            if let Some(existing) = cell.as_mut() {
                if existing.running() {
                    return Err("Monitoring is already running; stop it before starting again".into());
                }
                existing.config = config;
            } else {
                *cell = Some(MonitorEngine::new(config));
            }
            let engine = cell.as_mut().expect("the engine was just stored");
            engine.start(duration_ms)
        }
        "stop" => {
            let mut cell = lock_live();
            match cell.as_mut() {
                Some(engine) => Ok(engine.stop()),
                None => Ok(json!({
                    "action": "stop",
                    "running": false,
                    "live": false,
                    "state": "closed",
                    "frames_written": 0,
                    "underruns": 0,
                    "message": "No monitoring session is open in this process",
                })),
            }
        }
        "set_track_mode" => {
            let track = object_field(input, "track")?
                .as_u64()
                .ok_or("The audio monitor track must be a whole number")?;
            let mode_text = required_text(input, "mode")?;
            let mode = MonitorMode::parse(&mode_text)
                .ok_or_else(|| format!("The audio monitor mode {mode_text:?} is not recognised"))?;
            let mut tracks = config.tracks.clone();
            match tracks.iter_mut().find(|entry| entry.track == track) {
                Some(entry) => entry.mode = mode,
                None => tracks.push(TrackConfig {
                    track,
                    mode,
                    gain_db: 0.0,
                    muted: false,
                    source: TrackSource::Silence,
                }),
            }
            tracks.sort_by_key(|entry| entry.track);
            let mut cell = lock_live();
            if let Some(engine) = cell.as_mut() {
                if engine.running() {
                    let live = engine.config_mut();
                    match live.tracks.iter_mut().find(|entry| entry.track == track) {
                        Some(entry) => entry.mode = mode,
                        None => live.tracks.push(TrackConfig {
                            track,
                            mode,
                            gain_db: 0.0,
                            muted: false,
                            source: TrackSource::Silence,
                        }),
                    }
                }
            }
            Ok(json!({
                "action": "set_track_mode",
                "track": track,
                "mode": mode.as_str(),
                "tracks": tracks_json(&tracks),
            }))
        }
        "set_volume" => {
            let has_volume = input.get("volume_db").is_some_and(|value| !value.is_null());
            let has_muted = input.get("muted").is_some_and(|value| !value.is_null());
            if !has_volume && !has_muted {
                return Err("The audio monitor volume change names neither a level nor a mute".into());
            }
            let volume_db =
                check_volume_db("monitor volume", optional_f64(input, "volume_db", config.volume_db)?)?;
            let muted = optional_bool(input, "muted", config.muted)?;
            let mut cell = lock_live();
            if let Some(engine) = cell.as_mut() {
                if engine.running() {
                    engine.config_mut().volume_db = volume_db;
                    engine.config_mut().muted = muted;
                }
            }
            Ok(json!({
                "action": "set_volume",
                "volume_db": volume_db,
                "muted": muted,
            }))
        }
        "status" => {
            let cell = lock_live();
            match cell.as_ref() {
                // The engine reports the configuration it actually runs under.
                Some(engine) if engine.running() => Ok(engine.status()),
                _ => {
                    let mut receipt = json!({
                        "action": "status",
                        "running": false,
                        "live": false,
                        "state": "closed",
                        "frames_written": 0,
                        "underruns": 0,
                    });
                    receipt["device"] = json!(config.device);
                    receipt["sample_rate"] = json!(config.sample_rate);
                    receipt["channels"] = json!(config.channels);
                    receipt["buffer_ms"] = json!(config.buffer_ms);
                    receipt["volume_db"] = json!(config.volume_db);
                    receipt["muted"] = json!(config.muted);
                    receipt["default_mode"] = json!(config.default_mode.as_str());
                    receipt["tracks"] = json!(tracks_json(&config.tracks));
                    Ok(receipt)
                }
            }
        }
        "render_monitor" => {
            let output = required_text(input, "output")?;
            let bus_text = optional_text(input, "bus")?.unwrap_or_else(|| "monitor".into());
            let bus =
                Bus::parse(&bus_text).ok_or_else(|| format!("The audio monitor bus {bus_text:?} is not recognised"))?;
            let duration_ms = optional_u64(input, "duration_ms", DEFAULT_PLAYBACK_MS)?;
            if !(10..=60_000).contains(&duration_ms) {
                return Err("The audio monitor render must sit between 10 and 60000 milliseconds".into());
            }
            if config.tracks.is_empty() {
                return Err("The audio monitor render names no tracks".into());
            }
            let overwrite = optional_bool(input, "overwrite", false)?;
            render_monitor(&config, bus, Path::new(&output), duration_ms, overwrite)
        }
        _ => unreachable!("the action was checked against the catalogue above"),
    }
}

impl MonitorEngine {
    /// Mutable access to the configuration, for a live routing change.
    fn config_mut(&mut self) -> &mut MonitorConfig {
        &mut self.config
    }
}

/// The device catalogue receipt.
fn devices_receipt() -> Value {
    let devices = enumerate_devices();
    let default = devices.iter().find(|device| device.is_default).map(|device| device.id.clone());
    json!({
        "action": "devices",
        "backend": backend_name(),
        "default": default,
        "devices": devices
            .iter()
            .map(|device| json!({
                "id": device.id,
                "name": device.name,
                "is_default": device.is_default,
            }))
            .collect::<Vec<_>>(),
    })
}

/// The platform backend name, reported so a receipt says what drove the device.
fn backend_name() -> &'static str {
    #[cfg(target_os = "linux")]
    {
        "alsa"
    }
    #[cfg(target_os = "windows")]
    {
        "wasapi"
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows")))]
    {
        "none"
    }
}