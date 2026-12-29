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
//! the real device through the platform PCM backend, writes live samples to it
//! through a continuous non-blocking ring-buffered pump thread, and exposes a
//! lock-isolated live push path so the studio capture, preview, and recording
//! pipeline feeds real cue audio while honoring per-track `monitor_only`
//! exclusion on the program bus.
//!
//! Nothing here reaches outside the process except the device itself and the
//! files it reads and writes: the samples are plain double-precision floating
//! point over the track sources, the wave codec is written here, and the
//! device is driven through the `disc_os_ffi` backends that resolve the system
//! audio library at run time.

use std::collections::{BTreeMap, VecDeque};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock, RwLock};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

/// The result type this module reports in, matching the crate-wide convention.
type R<T> = Result<T, String>;

/// The amplitude a generated reference tone is written at, leaving headroom so
/// several monitored tones can be summed without the mix clipping before the
/// master level is applied.
const TONE_AMPLITUDE: f64 = 0.5;

/// Half-width in source samples for the Hann-windowed sinc resampler.
const SINC_HALF_WIDTH: isize = 8;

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
/// one box whatever operating system is underneath.
pub trait PcmOutput: Send {
    /// Write interleaved signed sixteen bit samples, reporting the frames the
    /// device accepted.
    fn write_i16_interleaved(&mut self, samples: &[i16]) -> R<u64>;
    /// Wait until every queued frame has been played.
    #[allow(dead_code)]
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
    /// The output audio tracks each source is carried on.
    pub source_routes: Vec<crate::audio_routing::SourceRoute>,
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
            source_routes: Vec::new(),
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
// Live routing mirror & non-blocking capture pump hook
// ---------------------------------------------------------------------------

/// Live snapshot of per-track monitoring routing and master level shared
/// between the studio capture/recorder pipeline, the Pro Audio Mixer UI, and
/// the audio monitor operation.
#[derive(Clone, Debug)]
pub struct LiveMonitorRouting {
    pub default_mode: MonitorMode,
    pub track_modes: BTreeMap<u64, MonitorMode>,
    pub source_routes: BTreeMap<u64, std::collections::BTreeSet<u64>>,
    pub volume_db: f64,
    pub muted: bool,
    pub running: bool,
    pub revision: u64,
}

impl Default for LiveMonitorRouting {
    fn default() -> Self {
        Self {
            default_mode: MonitorMode::Off,
            track_modes: BTreeMap::new(),
            source_routes: BTreeMap::new(),
            volume_db: 0.0,
            muted: false,
            running: false,
            revision: 0,
        }
    }
}

static ROUTING_REVISION: AtomicU64 = AtomicU64::new(0);
static MONITOR_RUNNING: AtomicBool = AtomicBool::new(false);

fn routing_cell() -> &'static RwLock<LiveMonitorRouting> {
    static ROUTING: OnceLock<RwLock<LiveMonitorRouting>> = OnceLock::new();
    ROUTING.get_or_init(|| RwLock::new(LiveMonitorRouting::default()))
}

fn active_pump_cell() -> &'static RwLock<Option<Arc<LivePumpHandle>>> {
    static PUMP: OnceLock<RwLock<Option<Arc<LivePumpHandle>>>> = OnceLock::new();
    PUMP.get_or_init(|| RwLock::new(None))
}

/// Monotonic revision counter bumped whenever monitor routing, master level,
/// or session state changes (from Pro Mixer UI, Operations tab, CLI, or MCP).
pub fn routing_revision() -> u64 {
    ROUTING_REVISION.load(Ordering::Relaxed)
}

/// Fast atomic check for whether a live monitoring pump is currently active.
pub fn is_running() -> bool {
    MONITOR_RUNNING.load(Ordering::Relaxed)
}

/// Read the current live routing table and master monitoring level.
pub fn live_routing_snapshot() -> LiveMonitorRouting {
    routing_cell()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone()
}

/// Read the active cue controls without copying the track table on every draw.
pub fn live_level() -> Option<(f64, bool)> {
    let routing = routing_cell().read().unwrap_or_else(|e| e.into_inner());
    routing.running.then_some((routing.volume_db, routing.muted))
}

/// Read the mixer track a route names, refusing a track outside the mixer.
fn route_track(input: &Value) -> R<u64> {
    let track = object_field(input, "track")?
        .as_u64()
        .ok_or("The audio route track must be a whole number")?;
    if track == 0 || track > crate::audio_routing::MAX_MIXER_TRACK {
        return Err(format!(
            "The audio route track must sit between 1 and {}",
            crate::audio_routing::MAX_MIXER_TRACK
        ));
    }
    Ok(track)
}

/// Read the output audio tracks a route names, refusing an empty list, a
/// duplicate, or a track outside the output audio track range.
fn route_output_tracks(input: &Value) -> R<std::collections::BTreeSet<u64>> {
    let entries = match input.get("output_tracks") {
        None | Some(Value::Null) => {
            return Err("The audio route names no output audio tracks".into())
        }
        Some(value) => value
            .as_array()
            .ok_or("The audio route output tracks must be an array")?,
    };
    let mut selected = std::collections::BTreeSet::new();
    for value in entries {
        let audio_track = value
            .as_u64()
            .ok_or("The audio route output tracks must be whole numbers")?;
        if audio_track == 0 || audio_track > crate::audio_routing::MAX_AUDIO_TRACK {
            return Err(format!(
                "The audio route output tracks must sit between 1 and {}",
                crate::audio_routing::MAX_AUDIO_TRACK
            ));
        }
        if !selected.insert(audio_track) {
            return Err(format!(
                "The audio route names output audio track {audio_track} twice"
            ));
        }
    }
    if selected.is_empty() {
        return Err("The audio route names no output audio tracks".into());
    }
    Ok(selected)
}

/// The live output routes, as the routing table holds them.
pub fn live_source_routes() -> Vec<crate::audio_routing::SourceRoute> {
    let guard = routing_cell().read().unwrap_or_else(|e| e.into_inner());
    guard
        .source_routes
        .iter()
        .map(|(track, tracks)| crate::audio_routing::SourceRoute {
            track: *track,
            tracks: tracks.clone(),
        })
        .collect()
}

/// Update a single track's live monitoring mode in the authoritative live
/// routing table (and running [`MonitorEngine`], if active), bumping
/// [`routing_revision`] only when the track's mode actually changes.
///
/// Using this single source of truth across Pro Mixer cue clicks, Operations
/// UI, MCP, and CLI guarantees that later updates from any surface immediately
/// take effect on live capture and recording without stale local overlays.
pub fn set_live_track_mode(track: u64, mode: MonitorMode) {
    let mut cell = lock_live();
    if let Some(engine) = cell.as_mut().filter(|e| e.running()) {
        let changed = match engine.config.tracks.iter_mut().find(|entry| entry.track == track) {
            Some(entry) if entry.mode == mode => false,
            Some(entry) => {
                entry.mode = mode;
                true
            }
            None => {
                engine.config.tracks.push(TrackConfig {
                    track,
                    mode,
                    gain_db: 0.0,
                    muted: false,
                    source: TrackSource::Silence,
                });
                engine.config.tracks.sort_by_key(|entry| entry.track);
                true
            }
        };
        if changed {
            engine.sync_live_params();
        }
        return;
    }
    drop(cell);
    let mut guard = routing_cell().write().unwrap_or_else(|e| e.into_inner());
    if guard.track_modes.get(&track) == Some(&mode) {
        return;
    }
    guard.track_modes.insert(track, mode);
    let rev = ROUTING_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    guard.revision = rev;
}

/// Update one source's live output route in the authoritative live routing
/// table (and running [`MonitorEngine`], if active), bumping
/// [`routing_revision`] only when the route actually changes.
///
/// The route names the output audio tracks the source is carried on, the way
/// OBS Studio assigns a source to its output tracks. A source that is not
/// routed to the program mix stays out of the recording and the stream.
pub fn set_live_source_route(track: u64, tracks: std::collections::BTreeSet<u64>) {
    let mut cell = lock_live();
    if let Some(engine) = cell.as_mut().filter(|e| e.running()) {
        let changed = match engine
            .config
            .source_routes
            .iter_mut()
            .find(|route| route.track == track)
        {
            Some(route) if route.tracks == tracks => false,
            Some(route) => {
                route.tracks = tracks;
                true
            }
            None => {
                engine
                    .config
                    .source_routes
                    .push(crate::audio_routing::SourceRoute { track, tracks });
                engine
                    .config
                    .source_routes
                    .sort_by_key(|route| route.track);
                true
            }
        };
        if changed {
            engine.sync_live_params();
        }
        return;
    }
    drop(cell);
    let mut guard = routing_cell().write().unwrap_or_else(|e| e.into_inner());
    if guard.source_routes.get(&track) == Some(&tracks) {
        return;
    }
    guard.source_routes.insert(track, tracks);
    let rev = ROUTING_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    guard.revision = rev;
}

/// Drop one source's live output route, so it falls back to the default
/// route: the program mix plus the isolated bus that belongs to it.
pub fn clear_live_source_route(track: u64) {
    let mut cell = lock_live();
    if let Some(engine) = cell.as_mut().filter(|e| e.running()) {
        let before = engine.config.source_routes.len();
        engine.config.source_routes.retain(|route| route.track != track);
        if engine.config.source_routes.len() != before {
            engine.sync_live_params();
        }
        return;
    }
    drop(cell);
    let mut guard = routing_cell().write().unwrap_or_else(|e| e.into_inner());
    if guard.source_routes.remove(&track).is_none() {
        return;
    }
    let rev = ROUTING_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    guard.revision = rev;
}

/// Synchronise the live routing mirror from a parsed [`MonitorConfig`] (for
/// example when loading persisted studio settings before a recording starts).
pub fn sync_routing_from_config(config: &MonitorConfig) {
    let mut guard = routing_cell().write().unwrap_or_else(|e| e.into_inner());
    // A general settings reload must not replace a running session's explicit
    // start parameters or subsequent edits. The pump publishes those changes.
    if guard.running {
        return;
    }
    guard.default_mode = config.default_mode;
    guard.track_modes.clear();
    for track in &config.tracks {
        guard.track_modes.insert(track.track, track.mode);
    }
    guard.source_routes = crate::audio_routing::routes_table(&config.source_routes);
    guard.volume_db = config.volume_db;
    guard.muted = config.muted;
    let rev = ROUTING_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    guard.revision = rev;
}

fn publish_routing(
    default_mode: MonitorMode,
    tracks: &[TrackConfig],
    source_routes: &[crate::audio_routing::SourceRoute],
    volume_db: f64,
    muted: bool,
    running: bool,
) {
    let mut guard = routing_cell().write().unwrap_or_else(|e| e.into_inner());
    MONITOR_RUNNING.store(running, Ordering::Relaxed);
    guard.default_mode = default_mode;
    guard.track_modes.clear();
    for track in tracks {
        guard.track_modes.insert(track.track, track.mode);
    }
    guard.source_routes = crate::audio_routing::routes_table(source_routes);
    guard.volume_db = volume_db;
    guard.muted = muted;
    guard.running = running;
    let rev = ROUTING_REVISION.fetch_add(1, Ordering::Relaxed) + 1;
    guard.revision = rev;
}

/// Push interleaved 16-bit PCM frames from the live studio capture, preview,
/// or recording pipeline into the active monitoring pump without blocking.
///
/// Returns `true` if a live monitoring session accepted the chunk, or `false`
/// when no live monitoring stream is running. If the bounded ring buffer is
/// full, the oldest queued chunk is dropped so the real-time capture thread is
/// never stalled.
pub fn push_live_monitor_pcm(sample_rate: u32, channels: u32, samples: &[i16]) -> bool {
    if samples.is_empty() || sample_rate == 0 || channels == 0 || !is_running() {
        return false;
    }
    let handle = active_pump_cell()
        .read()
        .unwrap_or_else(|e| e.into_inner())
        .clone();
    let Some(handle) = handle else {
        return false;
    };
    handle.enqueue_nonblocking(RingChunk {
        seq: 0,
        sample_rate,
        channels,
        samples: samples.to_vec(),
        apply_master: true,
    })
}

/// Start a live monitoring session from `config` if one is not already running,
/// opening the output device and launching the background pump thread without
/// playing an audible test burst (`0` initial burst frames).
///
/// Errors remain strictly scoped to monitoring so studio recording or preview
/// never fails when a machine has no playback hardware.
pub fn ensure_live_started(config: MonitorConfig) -> R<()> {
    let trimmed = config.device.trim();
    if matches!(
        trimmed.to_ascii_lowercase().as_str(),
        "disabled" | "none" | "off"
    ) {
        return Err("Audio monitoring device is disabled".into());
    }
    let mut cell = lock_live();
    if let Some(existing) = cell.as_ref() {
        if existing.running() {
            return Ok(());
        }
    }
    let mut engine = MonitorEngine::new(config);
    engine.start_live_pump()?;
    *cell = Some(engine);
    Ok(())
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

/// Read a real wave file as signed sixteen bit PCM without allocating
/// untrusted chunk sizes before verifying remaining file bounds.
pub fn read_wave_pcm16(path: &Path) -> R<WavePcm16> {
    let bytes = std::fs::read(path).map_err(|error| format!("{}: {error}", path.display()))?;
    read_wave_pcm16_bytes(&bytes)
}

/// Parse RIFF/WAVE signed 16-bit PCM bytes with strict bounds verification
/// against untrusted chunk headers (zero pre-validation allocation).
pub fn read_wave_pcm16_bytes(bytes: &[u8]) -> R<WavePcm16> {
    if bytes.len() < 12 {
        return Err("The wave file is truncated: header shorter than 12 bytes".into());
    }
    if &bytes[0..4] != b"RIFF" || &bytes[8..12] != b"WAVE" {
        return Err("The file is not a wave file".into());
    }
    let mut offset = 12usize;
    let mut format: Option<(u16, u32, u32, u16)> = None;
    let mut sound: Option<&[u8]> = None;
    while offset < bytes.len() {
        if bytes.len() - offset < 8 {
            break;
        }
        let name = [
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ];
        let size = u32::from_le_bytes([
            bytes[offset + 4],
            bytes[offset + 5],
            bytes[offset + 6],
            bytes[offset + 7],
        ]) as usize;
        offset += 8;
        let remaining = bytes.len() - offset;
        if size > remaining {
            return Err(format!(
                "The wave file is truncated: chunk declares {size} bytes with only {remaining} remaining"
            ));
        }
        let body = &bytes[offset..offset + size];
        offset += size;
        match &name {
            b"fmt " => format = Some(parse_wave_format(body)?),
            b"data" => sound = Some(body),
            _ => {}
        }
        if size % 2 == 1 && offset < bytes.len() {
            offset += 1;
        }
    }
    let (code, channels, rate, bits) = format.ok_or("The wave file carries no format")?;
    if code != 1 {
        return Err(format!(
            "The wave file holds encoding {code}; the monitor reads signed PCM only"
        ));
    }
    if bits != 16 {
        return Err(format!(
            "The wave file holds {bits}-bit samples; the monitor reads 16-bit"
        ));
    }
    if rate == 0 {
        return Err("The wave file carries no sample rate".into());
    }
    let body = sound.ok_or("The wave file carries no sound")?;
    if channels == 0 {
        return Err("The wave file carries no channels".into());
    }
    let frames = body.len() / (2 * channels as usize);
    let sample_count = frames * channels as usize;
    let mut samples = Vec::with_capacity(sample_count);
    for index in 0..sample_count {
        samples.push(i16::from_le_bytes([body[index * 2], body[index * 2 + 1]]));
    }
    Ok(WavePcm16 {
        sample_rate: rate,
        channels,
        samples,
    })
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
    if !path
        .extension()
        .is_some_and(|ext| ext.eq_ignore_ascii_case("wav"))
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
    let body_bytes = wave
        .samples
        .len()
        .checked_mul(2)
        .ok_or("Wave data length overflowed")?;
    let body_len = u32::try_from(body_bytes)
        .ok()
        .filter(|len| len.checked_add(36).is_some())
        .ok_or("Wave output exceeds the 4 GiB RIFF size limit")?;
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
// The mix & multichannel windowed-sinc resampling (R3 & R7)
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

/// Evaluate a single Hann-windowed sinc sample at fractional position `position`
/// inside `plane`, applying anti-aliasing low-pass cutoff `cutoff` (`<= 1.0`).
fn sample_windowed_sinc(plane: &[f64], position: f64, cutoff: f64) -> f64 {
    let center = position.floor() as isize;
    let len = plane.len() as isize;
    let a = SINC_HALF_WIDTH as f64;
    let mut sum = 0.0f64;
    let mut weight_sum = 0.0f64;
    for tap in (center - SINC_HALF_WIDTH + 1)..=(center + SINC_HALF_WIDTH) {
        if tap < 0 || tap >= len {
            continue;
        }
        let d = position - tap as f64;
        if d.abs() >= a {
            continue;
        }
        let sinc = if d.abs() < 1e-12 {
            cutoff
        } else {
            let x = std::f64::consts::PI * cutoff * d;
            x.sin() / (std::f64::consts::PI * d)
        };
        // Hann window over [-a, a]: 0.5 * (1 + cos(pi * d / a)).
        let window = 0.5 * (1.0 + (std::f64::consts::PI * d / a).cos());
        let w = sinc * window;
        sum += plane[tap as usize] * w;
        weight_sum += w;
    }
    if weight_sum.abs() > 1e-12 {
        sum / weight_sum
    } else {
        0.0
    }
}

/// Map one multi-channel source frame into `target` channels without
/// collapsing stereo or surround signals to mono.
fn map_frame_channels(src: &[f64], dst: &mut [f64]) {
    let sc = src.len();
    let dc = dst.len();
    if sc == 0 || dc == 0 {
        return;
    }
    if sc == dc {
        dst.copy_from_slice(src);
        return;
    }
    if sc == 1 {
        let mono = src[0];
        if dc == 2 {
            dst[0] = mono;
            dst[1] = mono;
        } else {
            // Distribute mono to front L/R; leave LFE/surrounds silent.
            dst.fill(0.0);
            dst[0] = mono;
            dst[1] = mono;
        }
        return;
    }
    if dc == 1 {
        let sum: f64 = src.iter().sum();
        dst[0] = sum / sc as f64;
        return;
    }
    if dc == 2 {
        const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
        match sc {
            3 => {
                // L, R, C -> L, R
                dst[0] = src[0] + INV_SQRT2 * src[2];
                dst[1] = src[1] + INV_SQRT2 * src[2];
            }
            4 => {
                // L, R, Ls, Rs -> L, R
                dst[0] = src[0] + INV_SQRT2 * src[2];
                dst[1] = src[1] + INV_SQRT2 * src[3];
            }
            6 => {
                // ITU-R BS.775 5.1 (L, R, C, LFE, Ls, Rs) -> stereo
                dst[0] = src[0] + INV_SQRT2 * src[2] + INV_SQRT2 * src[4];
                dst[1] = src[1] + INV_SQRT2 * src[2] + INV_SQRT2 * src[5];
            }
            8 => {
                // 7.1 (L, R, C, LFE, Ls, Rs, Lb, Rb) -> stereo
                dst[0] = src[0] + INV_SQRT2 * src[2] + 0.5 * (src[4] + src[6]);
                dst[1] = src[1] + INV_SQRT2 * src[2] + 0.5 * (src[5] + src[7]);
            }
            _ => {
                // Fold even channels to L and odd channels to R.
                let mut l = 0.0;
                let mut r = 0.0;
                let mut ln = 0usize;
                let mut rn = 0usize;
                for (ch, &v) in src.iter().enumerate() {
                    if ch % 2 == 0 {
                        l += v;
                        ln += 1;
                    } else {
                        r += v;
                        rn += 1;
                    }
                }
                dst[0] = if ln > 0 { l / (ln as f64).sqrt() } else { 0.0 };
                dst[1] = if rn > 0 { r / (rn as f64).sqrt() } else { 0.0 };
            }
        }
        return;
    }
    // General multichannel upmix / downmix preserving discrete channel order.
    dst.fill(0.0);
    let copy = sc.min(dc);
    dst[..copy].copy_from_slice(&src[..copy]);
    if sc > dc {
        for (extra_idx, &v) in src[dc..].iter().enumerate() {
            dst[extra_idx % dc] += v * std::f64::consts::FRAC_1_SQRT_2;
        }
    }
}

/// Resample and channel-map a read wave file onto the monitor bus in full
/// double precision, preserving stereo and multichannel separation, using
/// exact 1:1 copy when rates match, Hann-windowed sinc interpolation when
/// resampling, and zero-padding past end-of-file without silent looping.
fn resample_fold(
    wave: &WavePcm16,
    target_rate: u32,
    target_channels: u32,
    frames: usize,
) -> Vec<f64> {
    let target_ch = target_channels.max(1) as usize;
    let source_ch = wave.channels.max(1) as usize;
    let source_frames = wave.samples.len() / source_ch;
    let mut out = vec![0.0; frames * target_ch];
    if source_frames == 0 || frames == 0 {
        return out;
    }

    let source_rate = wave.sample_rate.max(1);
    let dst_rate = target_rate.max(1);
    let mut src_frame = vec![0.0f64; source_ch];

    if source_rate == dst_rate {
        // Bit-exact sample rate match: preserve every channel with zero
        // resampling distortion, and zero-pad beyond source_frames.
        let copy_frames = frames.min(source_frames);
        for frame in 0..copy_frames {
            for ch in 0..source_ch {
                src_frame[ch] = f64::from(wave.samples[frame * source_ch + ch]) / 32768.0;
            }
            map_frame_channels(&src_frame, &mut out[frame * target_ch..(frame + 1) * target_ch]);
        }
        return out;
    }

    // Separate per-channel planes so windowed-sinc operates per channel.
    let mut planes = vec![Vec::with_capacity(source_frames); source_ch];
    for frame in 0..source_frames {
        for ch in 0..source_ch {
            planes[ch].push(f64::from(wave.samples[frame * source_ch + ch]) / 32768.0);
        }
    }

    let ratio = f64::from(source_rate) / f64::from(dst_rate);
    let cutoff = (f64::from(dst_rate) / f64::from(source_rate)).min(1.0);
    for frame in 0..frames {
        let position = frame as f64 * ratio;
        if position >= source_frames as f64 {
            // End of source reached; leave remaining frames silent (no silent looping).
            break;
        }
        for ch in 0..source_ch {
            src_frame[ch] = sample_windowed_sinc(&planes[ch], position, cutoff);
        }
        map_frame_channels(&src_frame, &mut out[frame * target_ch..(frame + 1) * target_ch]);
    }
    out
}

/// Adapt live interleaved 16-bit PCM frames to the opened output stream's
/// exact sample rate and channel count, optionally applying the live master
/// monitor gain and mute.
fn adapt_live_pcm(
    samples: &[i16],
    source_rate: u32,
    source_channels: u32,
    target_rate: u32,
    target_channels: u32,
    apply_master: bool,
    volume_db: f64,
    muted: bool,
) -> Vec<i16> {
    let sc = source_channels.max(1) as usize;
    let tc = target_channels.max(1) as usize;
    let source_frames = samples.len() / sc;
    if source_frames == 0 {
        return Vec::new();
    }
    if apply_master && muted {
        let target_frames = if source_rate == target_rate {
            source_frames
        } else {
            ((source_frames as u64).saturating_mul(u64::from(target_rate.max(1)))
                / u64::from(source_rate.max(1)))
            .max(1) as usize
        };
        return vec![0i16; target_frames * tc];
    }

    let gain = if apply_master && volume_db != 0.0 {
        10f64.powf(volume_db / 20.0)
    } else {
        1.0
    };

    // Fast path: identical rate and channel count.
    if source_rate == target_rate && sc == tc {
        if !apply_master || volume_db == 0.0 {
            return samples[..source_frames * sc].to_vec();
        }
        return samples[..source_frames * sc]
            .iter()
            .map(|&s| (f64::from(s) * gain).clamp(-32768.0, 32767.0).round() as i16)
            .collect();
    }

    let target_frames = if source_rate == target_rate {
        source_frames
    } else {
        ((source_frames as u64).saturating_mul(u64::from(target_rate.max(1)))
            / u64::from(source_rate.max(1)))
        .max(1) as usize
    };
    let wave = WavePcm16 {
        sample_rate: source_rate.max(1),
        channels: source_channels.max(1),
        samples: samples[..source_frames * sc].to_vec(),
    };
    let mut mixed = resample_fold(&wave, target_rate, target_channels, target_frames);
    if gain != 1.0 {
        for v in &mut mixed {
            *v *= gain;
        }
    }
    to_i16(&mixed)
}

/// Materialise one track's source as `frames` interleaved samples at the
/// target rate and channel count starting at `start_frame`, as floating point
/// in the range -1..1.
fn materialize_source_from(
    source: &TrackSource,
    sample_rate: u32,
    channels: u32,
    start_frame: u64,
    frames: usize,
) -> R<Vec<f64>> {
    let channel_count = channels.max(1) as usize;
    match source {
        TrackSource::Silence => Ok(vec![0.0; frames * channel_count]),
        TrackSource::Tone { frequency_hz } => {
            if !frequency_hz.is_finite() || *frequency_hz <= 0.0 {
                return Err(format!(
                    "The reference tone names no frequency: {frequency_hz}"
                ));
            }
            let mut out = vec![0.0; frames * channel_count];
            let step = 2.0 * std::f64::consts::PI * frequency_hz / sample_rate as f64;
            for frame in 0..frames {
                let phase = step * (start_frame + frame as u64) as f64;
                let value = phase.sin() * TONE_AMPLITUDE;
                for channel in 0..channel_count {
                    out[frame * channel_count + channel] = value;
                }
            }
            Ok(out)
        }
        TrackSource::File { path } => {
            let wave = read_wave_pcm16(path)?;
            if start_frame == 0 {
                Ok(resample_fold(&wave, sample_rate, channels, frames))
            } else {
                let total = start_frame as usize + frames;
                let all = resample_fold(&wave, sample_rate, channels, total);
                Ok(all[start_frame as usize * channel_count..].to_vec())
            }
        }
    }
}

/// Render the requested bus: every track that contributes is materialised,
/// trimmed by its own gain, and summed. The master level is applied to the
/// monitor bus only, the way a cue fader leaves the program untouched.
fn render_mix_from(
    config: &MonitorConfig,
    bus: Bus,
    sample_rate: u32,
    channels: u32,
    start_frame: u64,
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
            let source =
                materialize_source_from(&track.source, sample_rate, channels, start_frame, frames)?;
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

/// Render a bus offline into samples at `(sample_rate, channels)` without
/// touching a device or a file.
fn render_at(
    config: &MonitorConfig,
    bus: Bus,
    sample_rate: u32,
    channels: u32,
    duration_ms: u64,
) -> R<Rendered> {
    let sample_rate = sample_rate.max(1);
    let channels = channels.max(1);
    let frames = (u64::from(sample_rate) * duration_ms.max(1) / 1000) as usize;
    let (mix, receipts) = render_mix_from(config, bus, sample_rate, channels, 0, frames)?;
    Ok(Rendered {
        samples: to_i16(&mix),
        receipts,
        frames,
    })
}

/// Render a bus offline into samples at the configuration's geometry.
fn render(config: &MonitorConfig, bus: Bus, duration_ms: u64) -> R<Rendered> {
    render_at(config, bus, config.sample_rate, config.channels, duration_ms)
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
// Continuous non-blocking ring-buffered monitoring pump
// ---------------------------------------------------------------------------

struct RingChunk {
    seq: u64,
    sample_rate: u32,
    channels: u32,
    samples: Vec<i16>,
    apply_master: bool,
}

/// Maximum duration per chunk for synchronous streaming writes
/// (`write_and_wait`), keeping hardware writes bounded so multi-second `start`
/// bursts (up to 60 000 ms) stream smoothly without hitting a fixed 5-second
/// timeout or blocking `stop()`.
const SYNC_WRITE_CHUNK_MS: u64 = 200;

/// Base slack added on top of the expected real-time playback duration when
/// waiting for the monitoring pump thread to process queued synchronous frames.
const SYNC_WRITE_SLACK_MS: u64 = 5_000;

/// Compute the proportional wait deadline for `frames_pending` frames playing
/// at `sample_rate` Hz: at least `SYNC_WRITE_SLACK_MS` plus twice the expected
/// real-time playback duration so valid long bursts never spuriously time out
/// while genuine device stalls still surface promptly.
pub(crate) fn sync_write_wait_budget(frames_pending: usize, sample_rate: u32) -> Duration {
    let rate = u64::from(sample_rate.max(1));
    let expected_ms = (frames_pending as u64)
        .saturating_mul(1_000)
        .saturating_add(rate - 1)
        / rate;
    Duration::from_millis(
        expected_ms
            .saturating_mul(2)
            .saturating_add(SYNC_WRITE_SLACK_MS),
    )
}

struct RingQueue {
    chunks: VecDeque<RingChunk>,
    queued_frames: usize,
    active_frames: usize,
    max_frames: usize,
    stop: bool,
    keepalive_enabled: bool,
    enqueued_seq: u64,
    processed_seq: u64,
    last_error: Option<String>,
}

struct LivePumpParams {
    volume_db: f64,
    muted: bool,
    default_mode: MonitorMode,
    tracks: Vec<TrackConfig>,
}

struct LivePumpStats {
    frames_written: AtomicU64,
    underruns: AtomicU64,
    live_chunks_received: AtomicU64,
    live_frames_dropped: AtomicU64,
    state: Mutex<&'static str>,
}

struct LivePumpHandle {
    ring: Mutex<RingQueue>,
    wake: Condvar,
    flushed: Condvar,
    params: Mutex<LivePumpParams>,
    stats: LivePumpStats,
    sample_rate: u32,
    channels: u32,
    is_float: bool,
}

impl LivePumpHandle {
    fn new(
        config: &MonitorConfig,
        sample_rate: u32,
        channels: u32,
        is_float: bool,
        initial_frames: u64,
        initial_underruns: u64,
        initial_state: &'static str,
    ) -> Self {
        let cap_ms = (u64::from(config.buffer_ms.max(10)) * 6).clamp(200, 2_000);
        let max_frames = ((u64::from(sample_rate.max(1)) * cap_ms) / 1_000).max(512) as usize;
        Self {
            ring: Mutex::new(RingQueue {
                chunks: VecDeque::new(),
                queued_frames: 0,
                active_frames: 0,
                max_frames,
                stop: false,
                keepalive_enabled: false,
                enqueued_seq: 0,
                processed_seq: 0,
                last_error: None,
            }),
            wake: Condvar::new(),
            flushed: Condvar::new(),
            params: Mutex::new(LivePumpParams {
                volume_db: config.volume_db,
                muted: config.muted,
                default_mode: config.default_mode,
                tracks: config.tracks.clone(),
            }),
            stats: LivePumpStats {
                frames_written: AtomicU64::new(initial_frames),
                underruns: AtomicU64::new(initial_underruns),
                live_chunks_received: AtomicU64::new(0),
                live_frames_dropped: AtomicU64::new(0),
                state: Mutex::new(initial_state),
            },
            sample_rate,
            channels,
            is_float,
        }
    }

    /// Push a chunk into the bounded ring buffer without blocking. Drops the
    /// oldest chunk when full so real-time capture never stalls.
    fn enqueue_nonblocking(&self, mut chunk: RingChunk) -> bool {
        let frames = chunk.samples.len() / chunk.channels.max(1) as usize;
        if frames == 0 {
            return false;
        }
        let mut queue = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if queue.stop {
            return false;
        }
        let mut dropped_any = false;
        while queue.queued_frames + frames > queue.max_frames {
            if let Some(oldest) = queue.chunks.pop_front() {
                let dropped = oldest.samples.len() / oldest.channels.max(1) as usize;
                queue.queued_frames = queue.queued_frames.saturating_sub(dropped);
                queue.processed_seq = queue.processed_seq.max(oldest.seq);
                dropped_any = true;
                self.stats
                    .live_frames_dropped
                    .fetch_add(dropped as u64, Ordering::Relaxed);
            } else {
                break;
            }
        }
        if dropped_any {
            self.flushed.notify_all();
        }
        queue.queued_frames += frames;
        queue.enqueued_seq += 1;
        chunk.seq = queue.enqueued_seq;
        queue.chunks.push_back(chunk);
        self.stats
            .live_chunks_received
            .fetch_add(1, Ordering::Relaxed);
        self.wake.notify_one();
        true
    }

    fn enqueue_sync_chunk(&self, mut chunk: RingChunk) -> R<u64> {
        let frames = chunk.samples.len() / chunk.channels.max(1) as usize;
        let mut queue = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        if queue.stop {
            return Err("The monitoring device is not open".into());
        }
        queue.queued_frames += frames;
        queue.enqueued_seq += 1;
        let seq = queue.enqueued_seq;
        chunk.seq = seq;
        queue.chunks.push_back(chunk);
        self.wake.notify_one();
        Ok(seq)
    }

    fn wait_for_seq(&self, target_seq: u64, wait_rate: u32) -> R<()> {
        let mut queue = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        let pending_frames = queue.queued_frames.saturating_add(queue.active_frames);
        let deadline = Instant::now() + sync_write_wait_budget(pending_frames, wait_rate);
        while queue.processed_seq < target_seq && !queue.stop {
            let now = Instant::now();
            if now >= deadline {
                return Err("Timed out waiting for the monitoring pump to write samples".into());
            }
            let (guard, _) = self
                .flushed
                .wait_timeout(queue, deadline - now)
                .unwrap_or_else(|e| e.into_inner());
            queue = guard;
        }
        if let Some(err) = queue.last_error.clone() {
            return Err(err);
        }
        if queue.stop && queue.processed_seq < target_seq {
            return Err("The monitoring device was stopped before the write completed".into());
        }
        Ok(())
    }

    /// Enqueue samples in bounded streaming chunks and wait for the pump thread
    /// to submit every chunk to the output device (used by
    /// `MonitorEngine::write_monitor` and `start_with_stream`). Keeps up to one
    /// chunk pipelined ahead with a proportional per-chunk wait deadline so
    /// 6 000..=60 000 ms bursts play continuously without spurious 5-second
    /// timeouts or blocking `stop()`.
    fn write_and_wait(&self, chunk: RingChunk) -> R<u64> {
        let channels = chunk.channels.max(1) as usize;
        let total_frames = chunk.samples.len() / channels;
        if total_frames == 0 {
            return Ok(0);
        }
        let sample_rate = chunk.sample_rate.max(1);
        let wait_rate = sample_rate.min(self.sample_rate.max(1));
        let max_chunk_frames =
            ((u64::from(sample_rate) * SYNC_WRITE_CHUNK_MS) / 1_000).max(256) as usize;

        if total_frames <= max_chunk_frames {
            let target_seq = self.enqueue_sync_chunk(chunk)?;
            self.wait_for_seq(target_seq, wait_rate)?;
            return Ok(total_frames as u64);
        }

        let max_chunk_samples = max_chunk_frames.saturating_mul(channels);
        let mut prev_seq: Option<u64> = None;
        let mut last_seq = 0u64;
        for slice in chunk.samples.chunks(max_chunk_samples) {
            let seq = self.enqueue_sync_chunk(RingChunk {
                seq: 0,
                sample_rate: chunk.sample_rate,
                channels: chunk.channels,
                samples: slice.to_vec(),
                apply_master: chunk.apply_master,
            })?;
            if let Some(wait_seq) = prev_seq {
                self.wait_for_seq(wait_seq, wait_rate)?;
            }
            prev_seq = Some(seq);
            last_seq = seq;
        }
        if last_seq > 0 {
            self.wait_for_seq(last_seq, wait_rate)?;
        }
        Ok(total_frames as u64)
    }

    fn update_params(&self, config: &MonitorConfig) {
        let mut params = self.params.lock().unwrap_or_else(|e| e.into_inner());
        params.volume_db = config.volume_db;
        params.muted = config.muted;
        params.default_mode = config.default_mode;
        params.tracks = config.tracks.clone();
    }

    fn enable_keepalive(&self) {
        let mut queue = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        queue.keepalive_enabled = true;
        self.wake.notify_one();
    }

    fn request_stop(&self) {
        let mut queue = self.ring.lock().unwrap_or_else(|e| e.into_inner());
        queue.stop = true;
        self.wake.notify_all();
        self.flushed.notify_all();
    }

    fn frames_written(&self) -> u64 {
        self.stats.frames_written.load(Ordering::Relaxed)
    }

    fn underruns(&self) -> u64 {
        self.stats.underruns.load(Ordering::Relaxed)
    }

    fn state(&self) -> &'static str {
        *self.stats.state.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn run_monitor_pump(
    mut stream: Box<dyn PcmOutput>,
    handle: Arc<LivePumpHandle>,
    chunk_ms: u32,
    initial_tone_frame: u64,
) -> R<()> {
    let chunk_duration = Duration::from_millis(u64::from(chunk_ms.clamp(10, 40)));
    let chunk_frames =
        ((u64::from(handle.sample_rate) * u64::from(chunk_ms.clamp(10, 40))) / 1_000).max(64)
            as usize;
    let mut tone_frame = initial_tone_frame;

    'pump: loop {
        let (maybe_chunk, keepalive) = {
            let queue = handle.ring.lock().unwrap_or_else(|e| e.into_inner());
            if queue.stop {
                break;
            }
            let mut queue = if queue.chunks.is_empty() {
                let (guard, _) = handle
                    .wake
                    .wait_timeout(queue, chunk_duration)
                    .unwrap_or_else(|e| e.into_inner());
                guard
            } else {
                queue
            };
            if queue.stop {
                break;
            }
            let chunk = queue.chunks.pop_front().map(|chunk| {
                let frames = chunk.samples.len() / chunk.channels.max(1) as usize;
                queue.queued_frames = queue.queued_frames.saturating_sub(frames);
                queue.active_frames = frames;
                let seq = chunk.seq;
                (chunk, seq)
            });
            (chunk, queue.keepalive_enabled)
        };

        let write_result = if let Some((chunk, chunk_seq)) = maybe_chunk {
            let (volume_db, muted) = {
                let params = handle.params.lock().unwrap_or_else(|e| e.into_inner());
                (params.volume_db, params.muted)
            };
            let adapted = adapt_live_pcm(
                &chunk.samples,
                chunk.sample_rate,
                chunk.channels,
                handle.sample_rate,
                handle.channels,
                chunk.apply_master,
                volume_db,
                muted,
            );
            // A capture callback can hand us seconds of PCM at once. Keep
            // the resampler continuous, but check Stop between device writes.
            // Synchronous writes have already been split by write_and_wait.
            let block_samples = if chunk.apply_master {
                chunk_frames * handle.channels as usize
            } else {
                adapted.len().max(1)
            };
            let mut res = Ok(());
            for block in adapted.chunks(block_samples) {
                if handle.ring.lock().unwrap_or_else(|e| e.into_inner()).stop {
                    break 'pump;
                }
                if let Err(error) = stream.write_i16_interleaved(block) {
                    res = Err(error);
                    break;
                }
            }
            handle
                .stats
                .frames_written
                .store(stream.frames_written(), Ordering::Relaxed);
            handle
                .stats
                .underruns
                .store(stream.underruns(), Ordering::Relaxed);
            *handle.stats.state.lock().unwrap_or_else(|e| e.into_inner()) = stream.state();
            {
                let mut queue = handle.ring.lock().unwrap_or_else(|e| e.into_inner());
                queue.active_frames = 0;
                queue.processed_seq = queue.processed_seq.max(chunk_seq);
                if let Err(ref err) = res {
                    queue.last_error = Some(err.clone());
                } else {
                    queue.last_error = None;
                }
                handle.flushed.notify_all();
            }
            res
        } else if !keepalive {
            continue;
        } else {
            // No external capture chunk arrived within the buffer period:
            // continuously pump phase-continuous monitored tones (or silence
            // keepalive) at live volume/mute so the output device never starves.
            let snapshot = {
                let params = handle.params.lock().unwrap_or_else(|e| e.into_inner());
                MonitorConfig {
                    device: String::new(),
                    sample_rate: handle.sample_rate,
                    channels: handle.channels,
                    buffer_ms: chunk_ms,
                    volume_db: params.volume_db,
                    muted: params.muted,
                    default_mode: params.default_mode,
                    tracks: params
                        .tracks
                        .iter()
                        .filter(|t| matches!(t.source, TrackSource::Tone { .. }))
                        .cloned()
                        .collect(),
                }
            };
            let samples = if snapshot.tracks.is_empty() || snapshot.muted {
                vec![0i16; chunk_frames * handle.channels as usize]
            } else {
                match render_mix_from(
                    &snapshot,
                    Bus::Monitor,
                    handle.sample_rate,
                    handle.channels,
                    tone_frame,
                    chunk_frames,
                ) {
                    Ok((mix, _)) => to_i16(&mix),
                    Err(_) => vec![0i16; chunk_frames * handle.channels as usize],
                }
            };
            tone_frame = tone_frame.saturating_add(chunk_frames as u64);
            stream.write_i16_interleaved(&samples).map(|_| ())
        };

        handle
            .stats
            .frames_written
            .store(stream.frames_written(), Ordering::Relaxed);
        handle
            .stats
            .underruns
            .store(stream.underruns(), Ordering::Relaxed);
        *handle.stats.state.lock().unwrap_or_else(|e| e.into_inner()) = stream.state();

        if write_result.is_err() {
            // Avoid tight-spinning if the audio device disconnected; wait for
            // stop or next write attempt.
            let queue = handle.ring.lock().unwrap_or_else(|e| e.into_inner());
            if queue.stop {
                break;
            }
            let _ = handle.wake.wait_timeout(queue, Duration::from_millis(50));
        }
    }

    let result = stream.stop();
    handle
        .stats
        .frames_written
        .store(stream.frames_written(), Ordering::Relaxed);
    handle
        .stats
        .underruns
        .store(stream.underruns(), Ordering::Relaxed);
    *handle.stats.state.lock().unwrap_or_else(|e| e.into_inner()) = stream.state();
    result
}

// ---------------------------------------------------------------------------
// The live engine
// ---------------------------------------------------------------------------

/// A live monitoring session: one real device stream driven by a continuous
/// non-blocking ring-buffered pump thread.
pub struct MonitorEngine {
    config: MonitorConfig,
    pump: Option<Arc<LivePumpHandle>>,
    worker: Option<JoinHandle<R<()>>>,
    running: bool,
    started_at: Option<Instant>,
}

impl MonitorEngine {
    /// A stopped engine holding a configuration, with no device open.
    pub fn new(config: MonitorConfig) -> Self {
        Self {
            config,
            pump: None,
            worker: None,
            running: false,
            started_at: None,
        }
    }

    /// Whether the device is open and carrying the monitor mix.
    pub fn running(&self) -> bool {
        self.running
    }

    /// Open the real device, render and play the initial confirmation mix at
    /// the device's actual opened geometry, and launch the continuous
    /// background monitoring pump so the device stays fed for live cueing.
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
        self.start_with_stream(stream, duration_ms)
    }

    /// Start a live monitoring pump with zero initial burst frames (used when
    /// live studio capture or Pro Mixer cue enables continuous monitoring).
    fn start_live_pump(&mut self) -> R<Value> {
        if self.running {
            return Ok(self.status());
        }
        let device = normalise_device(&self.config.device);
        let stream = open_stream(
            device,
            self.config.sample_rate.max(1),
            self.config.channels.max(1),
            self.config.buffer_ms.max(1),
        )?;
        self.start_with_stream(stream, 0)
    }

    /// Attach an already-opened [`PcmOutput`] stream, spawn the continuous
    /// background monitoring pump thread, and optionally write an initial
    /// confirmation burst (`duration_ms > 0`) through [`MonitorEngine::write_monitor`].
    pub fn start_with_stream(
        &mut self,
        stream: Box<dyn PcmOutput>,
        duration_ms: u64,
    ) -> R<Value> {
        if self.running {
            return Err("Monitoring is already running".into());
        }
        let actual_rate = stream.sample_rate().max(1);
        let actual_channels = stream.channels().max(1);
        let is_float = stream.is_float();
        let initial_frames = stream.frames_written();
        let initial_underruns = stream.underruns();
        let initial_state = stream.state();

        let initial_rendered = if duration_ms > 0 {
            Some(render_at(
                &self.config,
                Bus::Monitor,
                actual_rate,
                actual_channels,
                duration_ms,
            )?)
        } else {
            None
        };
        let initial_tone_frame = initial_rendered
            .as_ref()
            .map_or(0, |rendered| rendered.frames as u64);

        let handle = Arc::new(LivePumpHandle::new(
            &self.config,
            actual_rate,
            actual_channels,
            is_float,
            initial_frames,
            initial_underruns,
            initial_state,
        ));
        let thread_handle = Arc::clone(&handle);
        let chunk_ms = (self.config.buffer_ms / 2).clamp(10, 40);
        let worker = thread::Builder::new()
            .name("disc-audio-monitor-pump".into())
            .spawn(move || run_monitor_pump(stream, thread_handle, chunk_ms, initial_tone_frame))
            .map_err(|error| format!("Could not start the monitoring pump thread: {error}"))?;

        self.started_at = Some(Instant::now());
        self.running = true;
        self.pump = Some(Arc::clone(&handle));
        self.worker = Some(worker);

        if let Some(rendered) = initial_rendered {
            if !rendered.samples.is_empty() {
                if let Err(err) = self.write_monitor(&rendered.samples) {
                    let _ = self.stop();
                    return Err(err);
                }
            }
        }

        let receipt = self.status();
        handle.enable_keepalive();
        *active_pump_cell().write().unwrap_or_else(|e| e.into_inner()) = Some(handle);
        publish_routing(
            self.config.default_mode,
            &self.config.tracks,
            &self.config.source_routes,
            self.config.volume_db,
            self.config.muted,
            true,
        );
        Ok(receipt)
    }

    /// Write interleaved monitor-bus samples to the open device via the live
    /// pump, reporting the frames accepted.
    pub fn write_monitor(&mut self, samples: &[i16]) -> R<u64> {
        let pump = self
            .pump
            .as_ref()
            .ok_or("The monitoring device is not open")?;
        if samples.is_empty() {
            return Ok(0);
        }
        pump.write_and_wait(RingChunk {
            seq: 0,
            sample_rate: pump.sample_rate,
            channels: pump.channels,
            samples: samples.to_vec(),
            apply_master: false,
        })
    }

    /// Stop the continuous pump thread immediately without draining buffered
    /// audio, close the device, and report frames accepted by the device.
    pub fn stop(&mut self) -> Value {
        self.stop_session().unwrap_or_else(|error| {
            json!({"action": "stop", "running": false, "live": false, "state": "error", "error": error})
        })
    }

    fn stop_session(&mut self) -> R<Value> {
        *active_pump_cell().write().unwrap_or_else(|e| e.into_inner()) = None;
        if let Some(pump) = self.pump.as_ref() {
            pump.request_stop();
        }
        let result = self.worker.take().map_or(Ok(()), |worker| {
            worker.join().unwrap_or_else(|_| Err("The monitoring pump failed during playback".into()))
        });
        let mut receipt = self.status();
        self.pump = None;
        self.running = false;
        publish_routing(
            self.config.default_mode,
            &self.config.tracks,
            &self.config.source_routes,
            self.config.volume_db,
            self.config.muted,
            false,
        );
        result?;
        receipt["running"] = json!(false);
        receipt["live"] = json!(false);
        receipt["state"] = json!("stopped");
        Ok(receipt)
    }

    /// The live status: the device, the level, the per-track routing, and the
    /// frames and underruns the device has reported.
    pub fn status(&self) -> Value {
        match self.pump.as_ref() {
            Some(pump) => self.build_status(
                pump.frames_written(),
                pump.underruns(),
                pump.state(),
                pump.sample_rate,
                pump.channels,
                pump.is_float,
                true,
            ),
            None => self.build_status(
                0,
                0,
                "closed",
                self.config.sample_rate,
                self.config.channels,
                false,
                false,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn build_status(
        &self,
        frames_written: u64,
        underruns: u64,
        state: &'static str,
        sample_rate: u32,
        channels: u32,
        is_float: bool,
        live: bool,
    ) -> Value {
        let elapsed_ms = self
            .started_at
            .map(|start| start.elapsed().as_millis() as u64)
            .unwrap_or(0);
        json!({
            "action": "status",
            "running": self.running,
            "live": live,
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

    /// Push live parameter updates (volume, mute, track routing) to the
    /// running background pump thread and live routing mirror.
    fn sync_live_params(&self) {
        if let Some(pump) = self.pump.as_ref() {
            pump.update_params(&self.config);
        }
        publish_routing(
            self.config.default_mode,
            &self.config.tracks,
            &self.config.source_routes,
            self.config.volume_db,
            self.config.muted,
            self.running,
        );
    }

    /// Mutable access to the configuration, for a live routing change.
    fn config_mut(&mut self) -> &mut MonitorConfig {
        &mut self.config
    }
}

impl Drop for MonitorEngine {
    fn drop(&mut self) {
        if self.running || self.worker.is_some() {
            let _ = self.stop();
        }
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
    optional_text(input, name)?.ok_or_else(|| format!("The audio monitor names no {name}"))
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

/// Configuration keys allowed inside saved `audio_monitor` defaults in
/// `studio.json`. Request-scoped fields (`action`, `track`, `mode`, `output`,
/// `bus`, `duration_ms`, `overwrite`) and unknown keys are refused.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "device",
    "sample_rate",
    "channels",
    "buffer_ms",
    "volume_db",
    "muted",
    "default_mode",
    "tracks",
    "routes",
];

/// Validate a saved `audio_monitor` defaults object before persisting it to
/// `studio.json` (shared across `--settings-set`, MCP `settings_set`, the
/// Settings tab, and `studio.json` reload).
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown audio_monitor field {key:?}"));
        }
        if value.is_null() {
            return Err(format!("The audio monitor {key} cannot be null"));
        }
    }
    parse_config(&Value::Object(values.clone()))?;
    Ok(())
}

/// Validate a single dotted `audio.monitoring_*` field value against the same
/// strict configuration rules enforced on whole-JSON `audio_monitor` defaults.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let mut single = serde_json::Map::new();
    single.insert(field.to_owned(), value);
    validate_defaults(&single)
}

/// Read the monitoring configuration the input carries, applying the documented
/// defaults and refusing a field that is present but malformed.
pub fn parse_config(input: &Value) -> R<MonitorConfig> {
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
    config.source_routes = crate::audio_routing::parse_routes(input.get("routes"))?;
    Ok(config)
}

const ALLOWED_TRACK_FIELDS: &[&str] = &["track", "mode", "gain_db", "muted", "source"];
const ALLOWED_SOURCE_FIELDS: &[&str] = &["tone_hz", "file", "silence"];

/// Read the per-track routing table, refusing non-array values, unknown keys,
/// duplicate track numbers, or malformed fields.
fn parse_tracks(value: Option<&Value>, default_mode: MonitorMode) -> R<Vec<TrackConfig>> {
    let entries = match value {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::Array(entries)) => entries,
        Some(_) => return Err("The audio monitor tracks must be an array".into()),
    };
    let mut tracks = Vec::with_capacity(entries.len());
    let mut seen = std::collections::BTreeSet::new();
    for (index, entry) in entries.iter().enumerate() {
        let Some(object) = entry.as_object() else {
            return Err(format!("Audio monitor track {index} is not an object"));
        };
        for key in object.keys() {
            if !ALLOWED_TRACK_FIELDS.contains(&key.as_str()) {
                return Err(format!(
                    "Unknown audio monitor track {index} field {key:?}"
                ));
            }
        }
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
                MonitorMode::parse(text).ok_or_else(|| {
                    format!("Audio monitor track {track} mode {text:?} is not recognised")
                })?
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

/// Read one track's source, rejecting unknown keys and conflicting source
/// specifications (`tone_hz` + `file` + `silence`).
fn parse_source(track: u64, value: Option<&Value>) -> R<TrackSource> {
    let source = match value {
        None | Some(Value::Null) => return Ok(TrackSource::Silence),
        Some(value) => value,
    };
    let Some(object) = source.as_object() else {
        return Err(format!(
            "Audio monitor track {track} source must be an object"
        ));
    };
    let has_known = ALLOWED_SOURCE_FIELDS
        .iter()
        .any(|key| object.contains_key(*key));
    for key in object.keys() {
        if !ALLOWED_SOURCE_FIELDS.contains(&key.as_str()) {
            if !has_known {
                return Err(format!(
                    "Unknown audio monitor track {track} source field {key:?}; source names neither a tone, a file, nor silence"
                ));
            }
            return Err(format!(
                "Unknown audio monitor track {track} source field {key:?}"
            ));
        }
    }
    if object.is_empty() {
        return Ok(TrackSource::Silence);
    }

    let tone_val = object.get("tone_hz").filter(|v| !v.is_null());
    let file_val = object.get("file").filter(|v| !v.is_null());
    let silence_val = match object.get("silence") {
        None | Some(Value::Null) => None,
        Some(v) => Some(
            v.as_bool()
                .ok_or_else(|| format!("Audio monitor track {track} silence must be true or false"))?,
        ),
    };

    let spec_count = usize::from(tone_val.is_some())
        + usize::from(file_val.is_some())
        + usize::from(silence_val == Some(true));
    if spec_count > 1 {
        return Err(format!(
            "Audio monitor track {track} source must specify only one of tone_hz, file, or silence"
        ));
    }

    if let Some(frequency) = tone_val {
        let hertz = frequency
            .as_f64()
            .filter(|number| number.is_finite() && *number > 0.0)
            .ok_or_else(|| format!("Audio monitor track {track} tone must be a positive frequency"))?;
        return Ok(TrackSource::Tone { frequency_hz: hertz });
    }
    if let Some(path) = file_val {
        let text = path
            .as_str()
            .map(str::trim)
            .filter(|text| !text.is_empty())
            .ok_or_else(|| format!("Audio monitor track {track} file must be a path"))?;
        return Ok(TrackSource::File {
            path: PathBuf::from(text),
        });
    }
    if silence_val == Some(true) {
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
pub const ACTIONS: [&str; 9] = [
    "devices",
    "start",
    "stop",
    "set_track_mode",
    "set_source_route",
    "clear_source_route",
    "set_volume",
    "status",
    "render_monitor",
];

/// Run one audio monitor action against the input the caller assembled. The
/// configuration is read from the input; the live session is kept in the
/// process-wide cell so `--serve` and the GUI carry one monitor across calls.
pub fn operation(input: &Value) -> R<Value> {
    operation_with_fields(input, |_| true)
}

/// Settings fill missing configuration at startup. For a live level edit,
/// only fields the caller actually supplied may change the current cue.
pub(crate) fn operation_with_fields(input: &Value, requested: impl Fn(&str) -> bool) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .unwrap_or("status");
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "The audio monitor action {action:?} is not recognised"
        ));
    }
    let config = parse_config(input)?;
    match action {
        "devices" => Ok(devices_receipt()),
        "start" => {
            let duration_ms = optional_u64(input, "duration_ms", DEFAULT_PLAYBACK_MS)?;
            if !(10..=60_000).contains(&duration_ms) {
                return Err(
                    "The audio monitor playback must sit between 10 and 60000 milliseconds".into(),
                );
            }
            let mut cell = lock_live();
            if let Some(existing) = cell.as_mut() {
                if existing.running() {
                    return Err(
                        "Monitoring is already running; stop it before starting again".into(),
                    );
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
                Some(engine) => engine.stop_session(),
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
            let mut cell = lock_live();
            let result_tracks = if let Some(engine) = cell.as_mut().filter(|e| e.running()) {
                {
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
                    live.tracks.sort_by_key(|entry| entry.track);
                }
                engine.sync_live_params();
                tracks_json(&engine.config.tracks)
            } else {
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
                publish_routing(
                    config.default_mode,
                    &tracks,
                    &config.source_routes,
                    config.volume_db,
                    config.muted,
                    false,
                );
                tracks_json(&tracks)
            };
            Ok(json!({
                "action": "set_track_mode",
                "track": track,
                "mode": mode.as_str(),
                "tracks": result_tracks,
            }))
        }
        "set_source_route" => {
            let track = route_track(input)?;
            let selected = route_output_tracks(input)?;
            set_live_source_route(track, selected.clone());
            let routes = live_source_routes();
            Ok(json!({
                "action": "set_source_route",
                "track": track,
                "output_tracks": selected.iter().copied().collect::<Vec<u64>>(),
                "routes": crate::audio_routing::routes_json(&routes),
            }))
        }
        "clear_source_route" => {
            let track = route_track(input)?;
            clear_live_source_route(track);
            let routes = live_source_routes();
            Ok(json!({
                "action": "clear_source_route",
                "track": track,
                "routes": crate::audio_routing::routes_json(&routes),
            }))
        }
        "set_volume" => {
            // A settings-backed call can persist the effective level without
            // supplying edits. A bare engine request still needs a level.
            let has_volume = !input["volume_db"].is_null();
            let has_muted = !input["muted"].is_null();
            if !has_volume && !has_muted {
                return Err(
                    "The audio monitor volume change names neither a level nor a mute".into(),
                );
            }
            let mut cell = lock_live();
            let level = if let Some(engine) = cell.as_mut().filter(|e| e.running()) {
                if has_volume && requested("volume_db") {
                    engine.config_mut().volume_db = config.volume_db;
                }
                if has_muted && requested("muted") {
                    engine.config_mut().muted = config.muted;
                }
                engine.sync_live_params();
                &engine.config
            } else {
                publish_routing(
                    config.default_mode,
                    &config.tracks,
                    &config.source_routes,
                    config.volume_db,
                    config.muted,
                    false,
                );
                &config
            };
            Ok(json!({
                "action": "set_volume",
                "volume_db": level.volume_db,
                "muted": level.muted,
            }))
        }
        "status" => {
            let cell = lock_live();
            let mut receipt = match cell.as_ref() {
                // The engine reports the configuration it actually runs under.
                Some(engine) if engine.running() => engine.status(),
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
                    receipt
                }
            };
            receipt["routes"] = json!(crate::audio_routing::routes_json(&live_source_routes()));
            Ok(receipt)
        }
        "render_monitor" => {
            let output = required_text(input, "output")?;
            let bus_text = optional_text(input, "bus")?.unwrap_or_else(|| "monitor".into());
            let bus = Bus::parse(&bus_text)
                .ok_or_else(|| format!("The audio monitor bus {bus_text:?} is not recognised"))?;
            let duration_ms = optional_u64(input, "duration_ms", DEFAULT_PLAYBACK_MS)?;
            if !(10..=60_000).contains(&duration_ms) {
                return Err(
                    "The audio monitor render must sit between 10 and 60000 milliseconds".into(),
                );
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

/// The device catalogue receipt.
fn devices_receipt() -> Value {
    let devices = enumerate_devices();
    let default = devices
        .iter()
        .find(|device| device.is_default)
        .map(|device| device.id.clone());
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
