//! Room acoustics and reverb for audio and media.
//!
//! Everything here is plain safe Rust over the soundtrack types the product
//! already carries: there is no external program, no unsafe code, and the same
//! programme always produces the same output on every core count.
//!
//! The module holds two engines.
//!
//! - the algorithmic engine is a Schroeder network: eight damped comb filters
//!   feed four all-pass filters per channel, the right channel offset by a
//!   stereo spread so the two ears do not hear the same room. The comb
//!   feedback is solved from the requested reverberation time, so the network
//!   decays at the rate the request asks for rather than at a hard-coded one;
//! - the convolution engine convolves the programme with an impulse response
//!   the caller supplies, through a radix-2 fast Fourier transform laid out
//!   for overlap-add so a long response stays affordable.
//!
//! Around both engines sit the room figures a mix needs: early reflections
//! from the walls, a pre-delay that holds the reverb back from the direct
//! sound, a high-pass that keeps the mud out of the low end, a stereo width
//! control, a dry/wet balance and a peak ceiling that keeps the sum inside
//! the range a delivery format carries.
//!
//! The operation at the foot of the module carries its requests and its
//! reports as JSON, so the command line, the RPC surface and the settings
//! panel all speak the same document.

use crate::audio_io::{self, MediaProgram};
use crate::audio_mastering::Soundtrack;
use crate::memory_budget::{BudgetPolicy, DispatchLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_os_ffi::audio_out::AudioOutputSink;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

// ---------------------------------------------------------------------------
// The published constants of the network
// ---------------------------------------------------------------------------

/// The comb delay lengths of the network, in samples at forty-four-one
/// kilohertz.
const COMB_DELAYS: [usize; 8] = [1116, 1188, 1277, 1356, 1422, 1491, 1557, 1617];

/// The all-pass delay lengths of the network, in samples at forty-four-one
/// kilohertz.
const ALLPASS_DELAYS: [usize; 4] = [556, 441, 341, 225];

/// The stereo spread of the right channel, in samples at forty-four-one
/// kilohertz.
const STEREO_SPREAD: usize = 23;

/// The early-reflection tap delays, in milliseconds at room size 1.0.
const EARLY_DELAYS_MS: [f64; 8] = [7.1, 11.3, 17.7, 23.9, 31.1, 37.3, 43.7, 51.1];

/// The early-reflection tap gains.
const EARLY_GAINS: [f64; 8] = [0.62, -0.51, 0.44, -0.36, 0.30, -0.24, 0.19, -0.15];

/// Half-width (in source samples) of the windowed-sinc impulse resampler.
const RESAMPLE_HALF_TAPS: isize = 16;

/// The window the reverberation-time measurement reads its envelope over, in
/// seconds.
const MEASURE_WINDOW_SECONDS: f64 = 0.02;

/// The fall the reverberation-time measurement looks for, in decibels.
const MEASURE_FALL_DB: f64 = 60.0;

/// The diffusion a request gets when it names none.
const DEFAULT_DIFFUSION: f64 = 0.6;

/// The fewest early-reflection taps a request can ask for.
const MIN_EARLY_TAPS: usize = 2;

/// The most early-reflection taps a request can ask for.
const MAX_EARLY_TAPS: usize = 8;

/// The fewest feedback all-pass stages a request can ask for.
const MIN_DIFFUSION_STAGES: usize = 1;

/// The most feedback all-pass stages a request can ask for.
const MAX_DIFFUSION_STAGES: usize = 4;

/// The frames the streaming processor reads in one pass.
const STREAM_CHUNK_FRAMES: usize = 4_096;

/// The frames the live room writes to the sink in one pass.
const MONITOR_CHUNK_FRAMES: usize = 16_384;

// ---------------------------------------------------------------------------
// The rooms
// ---------------------------------------------------------------------------

/// A named room, with the acoustics it stands for.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Room {
    Studio,
    Room,
    Chamber,
    Hall,
    Cathedral,
    Plate,
    Spring,
}

impl Room {
    /// Every room the operation reads.
    pub const ALL: [Room; 7] = [
        Room::Studio,
        Room::Room,
        Room::Chamber,
        Room::Hall,
        Room::Cathedral,
        Room::Plate,
        Room::Spring,
    ];

    /// The name the request and the report carry.
    pub fn name(self) -> &'static str {
        match self {
            Room::Studio => "studio",
            Room::Room => "room",
            Room::Chamber => "chamber",
            Room::Hall => "hall",
            Room::Cathedral => "cathedral",
            Room::Plate => "plate",
            Room::Spring => "spring",
        }
    }

    /// The room a name stands for.
    pub fn parse(text: &str) -> Option<Room> {
        Room::ALL.into_iter().find(|room| room.name() == text)
    }

    /// The acoustics the room stands for.
    fn acoustics(self) -> Acoustics {
        match self {
            Room::Studio => Acoustics {
                size: 0.35,
                decay_s: 0.45,
                damping: 0.60,
                predelay_ms: 6.0,
            },
            Room::Room => Acoustics {
                size: 0.50,
                decay_s: 0.90,
                damping: 0.50,
                predelay_ms: 9.0,
            },
            Room::Chamber => Acoustics {
                size: 0.38,
                decay_s: 0.75,
                damping: 0.55,
                predelay_ms: 11.0,
            },
            Room::Hall => Acoustics {
                size: 0.75,
                decay_s: 2.20,
                damping: 0.35,
                predelay_ms: 18.0,
            },
            Room::Cathedral => Acoustics {
                size: 1.00,
                decay_s: 4.50,
                damping: 0.25,
                predelay_ms: 30.0,
            },
            Room::Plate => Acoustics {
                size: 0.30,
                decay_s: 1.40,
                damping: 0.20,
                predelay_ms: 5.0,
            },
            Room::Spring => Acoustics {
                size: 0.25,
                decay_s: 1.80,
                damping: 0.30,
                predelay_ms: 12.0,
            },
        }
    }
}

/// The acoustic figures a room preset carries.
#[derive(Debug, Clone, Copy)]
struct Acoustics {
    size: f64,
    decay_s: f64,
    damping: f64,
    predelay_ms: f64,
}

/// The engine a request names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    /// The built-in Schroeder network.
    Algorithmic,
    /// Convolution with an impulse response the request names.
    Convolution,
}

impl Engine {
    pub fn name(self) -> &'static str {
        match self {
            Engine::Algorithmic => "algorithmic",
            Engine::Convolution => "convolution",
        }
    }

    pub fn parse(text: &str) -> Option<Engine> {
        match text {
            "algorithmic" => Some(Engine::Algorithmic),
            "convolution" => Some(Engine::Convolution),
            _ => None,
        }
    }
}

/// What the operation does with the programme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Write the reverberated programme to a delivery.
    Render,
    /// Play the reverberated programme through the sound card.
    Monitor,
}

impl Action {
    pub fn name(self) -> &'static str {
        match self {
            Action::Render => "render",
            Action::Monitor => "monitor",
        }
    }

    pub fn parse(text: &str) -> Option<Action> {
        match text {
            "render" => Some(Action::Render),
            "monitor" => Some(Action::Monitor),
            _ => None,
        }
    }

    /// Every action the operation reads.
    pub const ALL: [Action; 2] = [Action::Render, Action::Monitor];
}

// ---------------------------------------------------------------------------
// The fields the operation reads
// ---------------------------------------------------------------------------

/// Every field the operation reads.
pub const FIELDS: &[&str] = &[
    "action",
    "source",
    "sources",
    "output",
    "output_directory",
    "report",
    "name_template",
    "engine",
    "room",
    "room_size",
    "decay_s",
    "damping",
    "diffusion",
    "predelay_ms",
    "mix",
    "reverb_gain_db",
    "low_cut_hz",
    "stereo_width",
    "early_reflections",
    "impulse_response",
    "peak_ceiling_db",
    "track",
    "downmix",
    "format",
    "bitrate_kbps",
    "overwrite",
    "strip_metadata",
    "hardware",
    "workers",
    "resource_mode",
];

/// The fields that describe the room itself.
const CONFIG_FIELDS: &[&str] = &[
    "engine",
    "room",
    "room_size",
    "decay_s",
    "damping",
    "diffusion",
    "predelay_ms",
    "mix",
    "reverb_gain_db",
    "low_cut_hz",
    "stereo_width",
    "early_reflections",
    "peak_ceiling_db",
];

/// The fields a saved settings document may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "engine",
    "room",
    "room_size",
    "decay_s",
    "damping",
    "diffusion",
    "predelay_ms",
    "mix",
    "reverb_gain_db",
    "low_cut_hz",
    "stereo_width",
    "early_reflections",
    "impulse_response",
    "peak_ceiling_db",
    "format",
    "bitrate_kbps",
    "downmix",
    "overwrite",
    "strip_metadata",
    "hardware",
    "workers",
    "resource_mode",
    "name_template",
];

// ---------------------------------------------------------------------------
// The configuration and the report
// ---------------------------------------------------------------------------

/// The complete acoustics a request resolves to.
#[derive(Debug, Clone, PartialEq)]
pub struct ReverbConfig {
    pub engine: Engine,
    pub room: Room,
    pub room_size: f64,
    pub decay_s: f64,
    pub damping: f64,
    pub diffusion: f64,
    pub predelay_ms: f64,
    pub mix: f64,
    pub reverb_gain_db: f64,
    pub low_cut_hz: f64,
    pub stereo_width: f64,
    pub early_reflections: bool,
    pub peak_ceiling_db: f64,
}

impl Default for ReverbConfig {
    fn default() -> Self {
        let acoustics = Room::Hall.acoustics();
        Self {
            engine: Engine::Algorithmic,
            room: Room::Hall,
            room_size: acoustics.size,
            decay_s: acoustics.decay_s,
            damping: acoustics.damping,
            diffusion: DEFAULT_DIFFUSION,
            predelay_ms: acoustics.predelay_ms,
            mix: 0.25,
            reverb_gain_db: 0.0,
            low_cut_hz: 120.0,
            stereo_width: 1.0,
            early_reflections: true,
            peak_ceiling_db: -1.0,
        }
    }
}

/// What the engine did to one programme.
#[derive(Debug, Clone)]
pub struct ReverbReport {
    pub engine: String,
    pub room: String,
    pub room_size: f64,
    pub decay_s: f64,
    pub damping: f64,
    pub diffusion: f64,
    pub predelay_ms: f64,
    pub mix: f64,
    pub reverb_gain_db: f64,
    pub low_cut_hz: f64,
    pub stereo_width: f64,
    pub early_reflections: bool,
    pub peak_ceiling_db: f64,
    pub channels: usize,
    pub sample_rate: u32,
    pub input_frames: usize,
    pub output_frames: usize,
    pub tail_frames: usize,
    pub tail_seconds: f64,
    pub decay_tail_frames: usize,
    pub input_peak_dbfs: f64,
    pub output_peak_dbfs: f64,
    pub wet_peak_dbfs: f64,
    pub measured_rt60_s: Option<f64>,
    pub ceiling_trim_db: f64,
    pub impulse_response: Option<String>,
    pub resource_mode: String,
    pub channel_workers: usize,
    pub memory_budget_bytes: u64,
}

impl ReverbReport {
    /// The report as the JSON document the operation writes.
    pub fn to_json(&self) -> Value {
        json!({
            "engine": self.engine,
            "room": self.room,
            "room_size": self.room_size,
            "decay_s": self.decay_s,
            "damping": self.damping,
            "diffusion": self.diffusion,
            "predelay_ms": self.predelay_ms,
            "mix": self.mix,
            "reverb_gain_db": self.reverb_gain_db,
            "low_cut_hz": self.low_cut_hz,
            "stereo_width": self.stereo_width,
            "early_reflections": self.early_reflections,
            "peak_ceiling_db": self.peak_ceiling_db,
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "input_frames": self.input_frames,
            "output_frames": self.output_frames,
            "tail_frames": self.tail_frames,
            "tail_seconds": self.tail_seconds,
            "decay_tail_frames": self.decay_tail_frames,
            "input_peak_dbfs": self.input_peak_dbfs,
            "output_peak_dbfs": self.output_peak_dbfs,
            "wet_peak_dbfs": self.wet_peak_dbfs,
            "measured_rt60_s": self.measured_rt60_s,
            "ceiling_trim_db": self.ceiling_trim_db,
            "impulse_response": self.impulse_response,
            "resource_mode": self.resource_mode,
            "channel_workers": self.channel_workers,
            "memory_budget_bytes": self.memory_budget_bytes,
        })
    }
}

/// The full request, read and checked.
#[derive(Debug, Clone)]
struct Request {
    action: Action,
    sources: Vec<PathBuf>,
    output: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    report: Option<PathBuf>,
    name_template: String,
    impulse_response: Option<PathBuf>,
    config: ReverbConfig,
    track: Option<usize>,
    downmix: bool,
    format: Option<String>,
    resolved_format: Option<AudioFormat>,
    bitrate_kbps: u32,
    overwrite: bool,
    strip_metadata: bool,
    hardware: bool,
    workers: usize,
    resource_mode: Option<ResourceMode>,
}

// ---------------------------------------------------------------------------
// The network
// ---------------------------------------------------------------------------

/// One damped comb filter.
#[derive(Debug, Clone)]
struct Comb {
    buffer: Vec<f64>,
    index: usize,
    feedback: f64,
    damping: f64,
    store: f64,
}

impl Comb {
    fn new(delay: usize, feedback: f64, damping: f64) -> Self {
        Self {
            buffer: vec![0.0; delay.max(2)],
            index: 0,
            feedback,
            damping,
            store: 0.0,
        }
    }

    /// The filter over one sample, returning the delayed signal.
    fn process(&mut self, input: f64) -> f64 {
        let output = self.buffer[self.index];
        self.store = output * (1.0 - self.damping) + self.store * self.damping;
        self.buffer[self.index] = input + self.store * self.feedback;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

/// One all-pass filter, which shapes the decay without changing its rate.
#[derive(Debug, Clone)]
struct Allpass {
    buffer: Vec<f64>,
    index: usize,
}

impl Allpass {
    fn new(delay: usize) -> Self {
        Self {
            buffer: vec![0.0; delay.max(2)],
            index: 0,
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        let buffered = self.buffer[self.index];
        let output = -input + buffered;
        self.buffer[self.index] = input + buffered * 0.5;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

/// The comb and all-pass filters of one channel.
#[derive(Debug, Clone)]
struct Channel {
    combs: Vec<Comb>,
    allpasses: Vec<Allpass>,
    stages: usize,
}

impl Channel {
    /// The network over one sample, returning the reverberated signal.
    ///
    /// Only the first `stages` all-pass filters run. Each one scatters the
    /// comb sum a little further in time, so the number of stages is the
    /// density of the late decay.
    fn process(&mut self, input: f64) -> f64 {
        let mut sum = 0.0;
        for comb in &mut self.combs {
            sum += comb.process(input);
        }
        for allpass in self.allpasses.iter_mut().take(self.stages) {
            sum = allpass.process(sum);
        }
        sum
    }

    /// The comb feedback the requested reverberation time asks for.
    ///
    /// A comb that delays by `d` seconds and repeats at `g` loses sixty
    /// decibels after `-3 * log10(g) / d` seconds, so `g` is
    /// `10^(-3 * d / rt60)`. Every comb then shares the same decay rate,
    /// which is what makes the network decay at the rate the request asks
    /// for.
    fn set_feedback(&mut self, rate: u32, decay_s: f64) {
        for comb in &mut self.combs {
            let seconds = comb.buffer.len() as f64 / f64::from(rate);
            comb.feedback = (10f64.powf(-3.0 * seconds / decay_s)).clamp(0.0, 0.995);
        }
    }

    /// The damping the request asks for, applied to every comb.
    fn set_damping(&mut self, damping: f64) {
        for comb in &mut self.combs {
            comb.damping = damping;
        }
    }
}

/// The number of feedback all-pass stages a diffusion asks for.
fn diffusion_stages(diffusion: f64) -> usize {
    let diffusion = diffusion.clamp(0.0, 1.0);
    let stages = MIN_DIFFUSION_STAGES
        + ((MAX_DIFFUSION_STAGES - MIN_DIFFUSION_STAGES) as f64 * diffusion).round() as usize;
    stages.clamp(MIN_DIFFUSION_STAGES, MAX_DIFFUSION_STAGES)
}

/// The number of early-reflection taps a diffusion asks for.
fn diffusion_taps(diffusion: f64) -> usize {
    let diffusion = diffusion.clamp(0.0, 1.0);
    let taps = MIN_EARLY_TAPS + ((MAX_EARLY_TAPS - MIN_EARLY_TAPS) as f64 * diffusion).round() as usize;
    taps.clamp(MIN_EARLY_TAPS, MAX_EARLY_TAPS)
}

/// Build the filters of one channel of the network.
fn build_channel(rate: u32, config: &ReverbConfig, channel_index: usize) -> Channel {
    let rate_scale = f64::from(rate) / 44_100.0;
    let size_scale = 0.7 + 0.5 * config.room_size;
    let spread = (STEREO_SPREAD as f64 * rate_scale).round() as usize;
    let offset = channel_index.saturating_mul(spread);
    let mut combs = Vec::with_capacity(COMB_DELAYS.len());
    for base in COMB_DELAYS {
        let delay = (((base as f64) * size_scale * rate_scale).round() as usize)
            .saturating_add(offset)
            .max(8);
        let seconds = delay as f64 / f64::from(rate);
        let feedback = (10f64.powf(-3.0 * seconds / config.decay_s)).clamp(0.0, 0.995);
        combs.push(Comb::new(delay, feedback, config.damping));
    }
    let mut allpasses = Vec::with_capacity(ALLPASS_DELAYS.len());
    for base in ALLPASS_DELAYS {
        let delay = (((base as f64) * size_scale * rate_scale).round() as usize)
            .saturating_add(offset)
            .max(8);
        allpasses.push(Allpass::new(delay));
    }
    Channel {
        combs,
        allpasses,
        stages: diffusion_stages(config.diffusion),
    }
}

/// The early reflections of one channel, as tap delays in samples and gains.
///
/// Every tap is built; the diffusion decides how many of them run. A room
/// with few taps answers with distinct echoes, a diffuse room with many
/// answers with a dense cluster.
fn build_early_reflections(rate: u32, config: &ReverbConfig, channel_index: usize) -> Vec<(usize, f64)> {
    let size_scale = 0.6 + 0.8 * config.room_size;
    let (stretch, trim) = match channel_index {
        0 => (1.0, 1.0),
        1 => (1.06, 0.90),
        n => (
            1.0 + 0.06 * (n.min(8) as f64),
            if n % 2 == 1 { 0.90 } else { 0.95 },
        ),
    };
    EARLY_DELAYS_MS
        .iter()
        .zip(EARLY_GAINS.iter())
        .map(|(&milliseconds, &gain)| {
            let delay = (((milliseconds * size_scale * stretch) / 1000.0) * f64::from(rate)).round();
            (delay.max(1.0) as usize, gain * trim)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// The streaming processor
// ---------------------------------------------------------------------------

/// A delay line of a fixed length, read one sample at a time.
///
/// The line returns the sample that went in `length` frames ago, so a line
/// of length zero passes the signal straight through.
#[derive(Debug, Clone)]
struct DelayLine {
    buffer: Vec<f64>,
    index: usize,
}

impl DelayLine {
    fn new(length: usize) -> Self {
        Self {
            buffer: vec![0.0; length],
            index: 0,
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        if self.buffer.is_empty() {
            return input;
        }
        let output = self.buffer[self.index];
        self.buffer[self.index] = input;
        self.index += 1;
        if self.index >= self.buffer.len() {
            self.index = 0;
        }
        output
    }
}

/// A one-pole high-pass that keeps its state between blocks.
#[derive(Debug, Clone)]
struct HighPass {
    alpha: f64,
    previous_input: f64,
    previous_output: f64,
}

impl HighPass {
    fn new(rate: u32, cutoff_hz: f64) -> Self {
        let mut alpha = 0.0;
        let nyquist = f64::from(rate) / 2.0;
        if cutoff_hz > 0.0 && cutoff_hz < nyquist {
            let dt = 1.0 / f64::from(rate);
            let rc = 1.0 / (2.0 * PI * cutoff_hz);
            alpha = rc / (rc + dt);
        }
        Self {
            alpha,
            previous_input: 0.0,
            previous_output: 0.0,
        }
    }

    fn process(&mut self, input: f64) -> f64 {
        if self.alpha <= 0.0 {
            return input;
        }
        let output = self.alpha * (self.previous_output + input - self.previous_input);
        self.previous_input = input;
        self.previous_output = output;
        output
    }
}

/// Uniformly partitioned overlap-add convolution of a running signal with an
/// impulse response of arbitrary length.
///
/// Partitioning keeps FFT sizes bounded to `2 * STREAM_CHUNK_FRAMES` even for
/// multi-minute impulse responses while remaining mathematically identical to
/// direct linear convolution.
#[derive(Debug, Clone)]
struct StreamConvolution {
    /// Frequency-domain partitions `H_0 .. H_{P-1}`, each `(re, im)` of length `size`.
    partitions: Vec<(Vec<f64>, Vec<f64>)>,
    /// Frequency-domain delay line of the `P - 1` most recent completed input blocks.
    fdl: Vec<(Vec<f64>, Vec<f64>)>,
    /// Whether each slot in `fdl` carries non-zero energy.
    fdl_active: Vec<bool>,
    /// Next write index into `fdl`.
    fdl_head: usize,
    /// The length of the impulse response, in frames.
    length: usize,
    /// FFT size (`2 * block`).
    size: usize,
    /// Partition block size (power of two, at most `STREAM_CHUNK_FRAMES`).
    block: usize,
    /// Samples accumulated in the current partial `block`-sample frame.
    cur_block: Vec<f64>,
    /// Sliding overlap-add accumulator of length `size = 2 * block`.
    future: Vec<f64>,
    /// Tail frames remaining to flush after the last input block.
    tail_remaining: usize,
    scratch_re: Vec<f64>,
    scratch_im: Vec<f64>,
}

fn try_vec_zeroed(len: usize, what: &str) -> R<Vec<f64>> {
    let mut vec = Vec::new();
    vec.try_reserve_exact(len)
        .map_err(|error| format!("Could not allocate {what}: {error}"))?;
    vec.resize(len, 0.0);
    Ok(vec)
}

impl StreamConvolution {
    /// Estimate the heap memory footprint of one convolution channel for an
    /// impulse of `length` frames.
    fn estimated_bytes(length: usize) -> u64 {
        let length = length.max(1);
        let block = length.min(STREAM_CHUNK_FRAMES).next_power_of_two().max(1);
        let size = block.saturating_mul(2);
        let num_partitions = length.div_ceil(block);
        let fdl_len = num_partitions.saturating_sub(1);
        let spectrum_bytes = (size as u64)
            .saturating_mul(2)
            .saturating_mul(std::mem::size_of::<f64>() as u64);
        let part_bytes = (num_partitions as u64).saturating_mul(spectrum_bytes);
        let fdl_bytes = (fdl_len as u64).saturating_mul(spectrum_bytes);
        let scratch_bytes = (size as u64)
            .saturating_mul(3)
            .saturating_add(block as u64)
            .saturating_mul(std::mem::size_of::<f64>() as u64);
        part_bytes
            .saturating_add(fdl_bytes)
            .saturating_add(scratch_bytes)
    }

    fn try_new(impulse: &[f64]) -> R<Self> {
        let length = impulse.len().max(1);
        let block = length.min(STREAM_CHUNK_FRAMES).next_power_of_two().max(1);
        let size = block
            .checked_mul(2)
            .ok_or_else(|| "Convolution FFT size overflow".to_string())?;
        let num_partitions = length.div_ceil(block);
        let mut partitions = Vec::new();
        partitions
            .try_reserve_exact(num_partitions)
            .map_err(|error| format!("Could not allocate convolution partitions: {error}"))?;
        for part in 0..num_partitions {
            let start = part * block;
            let end = (start + block).min(impulse.len());
            let mut re = try_vec_zeroed(size, "convolution partition real spectrum")?;
            let mut im = try_vec_zeroed(size, "convolution partition imaginary spectrum")?;
            if start < end {
                re[..end - start].copy_from_slice(&impulse[start..end]);
            }
            fft(&mut re, &mut im, false);
            partitions.push((re, im));
        }
        let fdl_len = num_partitions.saturating_sub(1);
        let mut fdl = Vec::new();
        fdl.try_reserve_exact(fdl_len)
            .map_err(|error| format!("Could not allocate convolution delay line: {error}"))?;
        for _ in 0..fdl_len {
            let re = try_vec_zeroed(size, "convolution FDL real spectrum")?;
            let im = try_vec_zeroed(size, "convolution FDL imaginary spectrum")?;
            fdl.push((re, im));
        }
        let fdl_active = vec![false; fdl_len];
        let mut cur_block = Vec::new();
        cur_block
            .try_reserve_exact(block)
            .map_err(|error| format!("Could not allocate convolution block buffer: {error}"))?;
        let future = try_vec_zeroed(size, "convolution overlap accumulator")?;
        let scratch_re = try_vec_zeroed(size, "convolution FFT real scratch")?;
        let scratch_im = try_vec_zeroed(size, "convolution FFT imaginary scratch")?;
        Ok(Self {
            partitions,
            fdl,
            fdl_active,
            fdl_head: 0,
            length,
            size,
            block,
            cur_block,
            future,
            tail_remaining: length - 1,
            scratch_re,
            scratch_im,
        })
    }

    #[cfg(test)]
    fn new(impulse: &[f64]) -> Self {
        Self::try_new(impulse).expect("convolution allocates")
    }

    /// The length of the impulse response, in frames.
    fn frames(&self) -> usize {
        self.length
    }

    /// Shift `future` forward by one `block` and accumulate contributions from
    /// all past blocks `p = 1 .. P - 1` into `future[0..size]`.
    fn advance_block(&mut self) {
        self.future.copy_within(self.block..self.size, 0);
        self.future[self.block..self.size].fill(0.0);
        let fdl_len = self.fdl.len();
        if fdl_len == 0 {
            return;
        }
        let mut any_active = false;
        self.scratch_re.fill(0.0);
        self.scratch_im.fill(0.0);
        for lag in 1..self.partitions.len() {
            let slot = (self.fdl_head + fdl_len - lag) % fdl_len;
            if !self.fdl_active[slot] {
                continue;
            }
            any_active = true;
            let (ref x_re, ref x_im) = self.fdl[slot];
            let (ref h_re, ref h_im) = self.partitions[lag];
            for index in 0..self.size {
                let (a_re, a_im) = (x_re[index], x_im[index]);
                let (b_re, b_im) = (h_re[index], h_im[index]);
                self.scratch_re[index] += a_re * b_re - a_im * b_im;
                self.scratch_im[index] += a_re * b_im + a_im * b_re;
            }
        }
        if any_active {
            fft(&mut self.scratch_re, &mut self.scratch_im, true);
            for index in 0..self.size {
                self.future[index] += self.scratch_re[index];
            }
        }
    }

    /// Push the current `cur_block` (of length `block`) into the FDL and
    /// advance to the next block.
    fn finish_partial_block(&mut self) {
        let fdl_len = self.fdl.len();
        if fdl_len > 0 {
            let has_energy = self.cur_block.iter().any(|&v| v != 0.0);
            if has_energy {
                self.scratch_re.fill(0.0);
                self.scratch_im.fill(0.0);
                self.scratch_re[..self.block].copy_from_slice(&self.cur_block);
                fft(&mut self.scratch_re, &mut self.scratch_im, false);
                let (ref mut dst_re, ref mut dst_im) = self.fdl[self.fdl_head];
                dst_re.copy_from_slice(&self.scratch_re);
                dst_im.copy_from_slice(&self.scratch_im);
                self.fdl_active[self.fdl_head] = true;
            } else {
                self.fdl_active[self.fdl_head] = false;
            }
            self.fdl_head = (self.fdl_head + 1) % fdl_len;
        }
        self.cur_block.clear();
        self.advance_block();
    }

    /// The convolution of `input`, written into `output`.
    ///
    /// The output is the same length as the input; the tail of the response
    /// comes out of the blocks that follow.
    fn process(&mut self, input: &[f64], output: &mut [f64]) {
        if !input.is_empty() {
            self.tail_remaining = self.length - 1;
        }
        let mut read = 0usize;
        let mut written = 0usize;
        while read < input.len() {
            let q = self.cur_block.len();
            let take = (self.block - q).min(input.len() - read);
            let sub = &input[read..read + take];
            read += take;

            if q == 0 && take == self.block {
                // Fast path for full block-aligned chunks: one forward FFT
                // feeds both H_0 and the frequency-domain delay line.
                self.scratch_re.fill(0.0);
                self.scratch_im.fill(0.0);
                self.scratch_re[..self.block].copy_from_slice(sub);
                fft(&mut self.scratch_re, &mut self.scratch_im, false);
                let fdl_len = self.fdl.len();
                if fdl_len > 0 {
                    let (ref mut dst_re, ref mut dst_im) = self.fdl[self.fdl_head];
                    dst_re.copy_from_slice(&self.scratch_re);
                    dst_im.copy_from_slice(&self.scratch_im);
                    self.fdl_active[self.fdl_head] = sub.iter().any(|&v| v != 0.0);
                    self.fdl_head = (self.fdl_head + 1) % fdl_len;
                }
                let (ref h0_re, ref h0_im) = self.partitions[0];
                for index in 0..self.size {
                    let (a_re, a_im) = (self.scratch_re[index], self.scratch_im[index]);
                    let (b_re, b_im) = (h0_re[index], h0_im[index]);
                    self.scratch_re[index] = a_re * b_re - a_im * b_im;
                    self.scratch_im[index] = a_re * b_im + a_im * b_re;
                }
                fft(&mut self.scratch_re, &mut self.scratch_im, true);
                for index in 0..self.size {
                    self.future[index] += self.scratch_re[index];
                }
                let out_take = take.min(output.len().saturating_sub(written));
                output[written..written + out_take].copy_from_slice(&self.future[..out_take]);
                written += take;
                self.advance_block();
            } else {
                // Sub-block path: convolve `sub` against H_0 and add at offset `q`.
                self.scratch_re.fill(0.0);
                self.scratch_im.fill(0.0);
                self.scratch_re[..take].copy_from_slice(sub);
                fft(&mut self.scratch_re, &mut self.scratch_im, false);
                let (ref h0_re, ref h0_im) = self.partitions[0];
                for index in 0..self.size {
                    let (a_re, a_im) = (self.scratch_re[index], self.scratch_im[index]);
                    let (b_re, b_im) = (h0_re[index], h0_im[index]);
                    self.scratch_re[index] = a_re * b_re - a_im * b_im;
                    self.scratch_im[index] = a_re * b_im + a_im * b_re;
                }
                fft(&mut self.scratch_re, &mut self.scratch_im, true);
                let span = self.size - q;
                for index in 0..span {
                    self.future[q + index] += self.scratch_re[index];
                }
                let out_take = take.min(output.len().saturating_sub(written));
                output[written..written + out_take]
                    .copy_from_slice(&self.future[q..q + out_take]);
                written += take;
                self.cur_block.extend_from_slice(sub);
                if self.cur_block.len() == self.block {
                    self.finish_partial_block();
                }
            }
        }
        for slot in output.iter_mut().skip(written) {
            *slot = 0.0;
        }
    }

    /// Feed `count` zeros through the convolution without computing redundant
    /// forward FFTs, writing the resulting tail samples into `output[..count]`.
    fn process_zeros(&mut self, output: &mut [f64], count: usize) {
        let mut written = 0usize;
        while written < count {
            let q = self.cur_block.len();
            let take = (self.block - q).min(count - written);
            output[written..written + take].copy_from_slice(&self.future[q..q + take]);
            written += take;
            if q == 0 && take == self.block {
                let fdl_len = self.fdl.len();
                if fdl_len > 0 {
                    self.fdl_active[self.fdl_head] = false;
                    self.fdl_head = (self.fdl_head + 1) % fdl_len;
                }
                self.advance_block();
            } else {
                self.cur_block.resize(q + take, 0.0);
                if self.cur_block.len() == self.block {
                    self.finish_partial_block();
                }
            }
        }
    }

    /// The tail of the response that is still to come out.
    ///
    /// The tail is drained as it is written, so a caller that takes the tail
    /// in pieces gets all of it and none of it twice.
    fn flush(&mut self, output: &mut [f64]) -> usize {
        let written = self.tail_remaining.min(output.len());
        if written > 0 {
            self.process_zeros(output, written);
        }
        for slot in output.iter_mut().skip(written) {
            *slot = 0.0;
        }
        self.tail_remaining -= written;
        written
    }
}

/// One channel of the streaming room.
#[derive(Debug, Clone)]
struct StreamRoom {
    pre_delay: DelayLine,
    early: Vec<DelayLine>,
    early_gains: Vec<f64>,
    early_taps: usize,
    network: Option<Channel>,
    convolution: Option<StreamConvolution>,
    high_pass: HighPass,
}

impl StreamRoom {
    /// The room over one block of a channel, returning the signal the room
    /// produced and the signal the measurement reads.
    ///
    /// The first is the room itself, the second is that signal after the low
    /// cut. The measurement reads the first, so the low cut does not colour
    /// the reverberation time.
    fn process(&mut self, input: &[f64], output: &mut [f64], measured: &mut [f64]) {
        let mut delayed = Vec::with_capacity(input.len());
        for value in input {
            delayed.push(self.pre_delay.process(*value));
        }
        if let Some(network) = self.network.as_mut() {
            let mut source = delayed.clone();
            for (line, gain) in self
                .early
                .iter_mut()
                .zip(self.early_gains.iter())
                .take(self.early_taps)
            {
                for (index, value) in delayed.iter().enumerate() {
                    source[index] += line.process(*value) * gain;
                }
            }
            for (index, value) in source.iter().enumerate() {
                let room = network.process(*value);
                measured[index] = room;
                output[index] = self.high_pass.process(room);
            }
        } else if let Some(convolution) = self.convolution.as_mut() {
            convolution.process(&delayed, output);
            for index in 0..output.len() {
                measured[index] = output[index];
                output[index] = self.high_pass.process(output[index]);
            }
        } else {
            for index in 0..input.len() {
                measured[index] = input[index];
                output[index] = input[index];
            }
        }
    }

    /// The tail of the room, written into `output` and `measured`.
    ///
    /// The room owes nothing unless it is running the convolution engine, for
    /// the response rings on past the programme.
    fn flush(&mut self, output: &mut [f64], measured: &mut [f64]) -> usize {
        let convolution = match self.convolution.as_mut() {
            Some(convolution) => convolution,
            None => return 0,
        };
        let written = convolution.flush(output);
        for index in 0..written {
            measured[index] = output[index];
            output[index] = self.high_pass.process(output[index]);
        }
        written
    }
}

/// Stereo mid/side channel pairs for a given channel count.
fn stereo_width_pairs(channels: usize) -> &'static [(usize, usize)] {
    match channels {
        0 | 1 => &[],
        2 | 3 => &[(0, 1)],
        4 => &[(0, 1), (2, 3)],
        5 => &[(0, 1), (3, 4)],
        6 | 7 => &[(0, 1), (4, 5)],
        _ => &[(0, 1), (4, 5), (6, 7)],
    }
}

/// Apply stereo width (mid/side) across interleaved stereo pairs.
fn apply_stereo_width_interleaved(buf: &mut [f64], channels: usize, frames: usize, width: f64) {
    for &(left_ch, right_ch) in stereo_width_pairs(channels) {
        for frame in 0..frames {
            let base = frame * channels;
            let left = buf[base + left_ch];
            let right = buf[base + right_ch];
            let mid = 0.5 * (left + right);
            let side = 0.5 * (left - right);
            buf[base + left_ch] = mid + width * side;
            buf[base + right_ch] = mid - width * side;
        }
    }
}

/// Apply stereo width (mid/side) across planar channel buffers.
fn apply_stereo_width_planar(channels: &mut [Vec<f64>], width: f64) {
    let count = channels.len();
    for &(left_ch, right_ch) in stereo_width_pairs(count) {
        let (first, second) = channels.split_at_mut(right_ch);
        let left_buf = &mut first[left_ch];
        let right_buf = &mut second[0];
        let frames = left_buf.len().min(right_buf.len());
        for frame in 0..frames {
            let left = left_buf[frame];
            let right = right_buf[frame];
            let mid = 0.5 * (left + right);
            let side = 0.5 * (left - right);
            left_buf[frame] = mid + width * side;
            right_buf[frame] = mid - width * side;
        }
    }
}

/// Resolve the effective worker count for `policy`, honoring an explicit
/// non-zero `requested` budget without arbitrary ceilings and defaulting to
/// the host's multicore baseline when `requested == 0`.
fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        requested
    } else {
        policy.runtime_limits().parallel_encodes.max(1)
    }
}

/// Resolve an optional per-request `resource_mode` into a `BudgetPolicy`
/// without mutating global `memory_budget` state.
pub fn resolve_resource_policy(resource_mode: Option<ResourceMode>) -> BudgetPolicy {
    match resource_mode {
        Some(mode) => crate::memory_budget::system_policy_for(mode),
        None => crate::memory_budget::shared_system_policy(),
    }
}

/// Reserve `host_bytes` against `policy` in Standard/Performance modes while
/// lifting software budget caps in YOLO mode (R16), without mutating global
/// `memory_budget` configuration.
fn reserve_for_policy(
    policy: &BudgetPolicy,
    host_bytes: u64,
    context: &str,
) -> R<Option<DispatchLease>> {
    if policy.mode.is_yolo() || host_bytes == 0 {
        return Ok(None);
    }
    let ceiling = policy.system_ceiling();
    if host_bytes > ceiling {
        return Err(format!(
            "audio_reverb: {context} requires {host_bytes} bytes which exceeds the {} memory ceiling ({ceiling} bytes)",
            policy.mode.key()
        ));
    }
    if policy.capacity.system_available != 0 && host_bytes > policy.capacity.system_available {
        return Err(format!(
            "audio_reverb: {context} requires {host_bytes} bytes which exceeds currently available memory ({} bytes)",
            policy.capacity.system_available
        ));
    }
    match crate::memory_budget::reserve_dispatch(policy, host_bytes, None) {
        Ok(lease) => Ok(Some(lease)),
        Err(err) => {
            let shared_mode = crate::memory_budget::shared_config().mode;
            if policy.mode == ResourceMode::Performance
                && shared_mode == ResourceMode::Standard
                && host_bytes <= ceiling
            {
                let live_reserved = crate::memory_budget::shared_reserved_host_bytes();
                let total = live_reserved.saturating_add(host_bytes);
                if total <= ceiling {
                    return Ok(None);
                }
            }
            Err(format!(
                "audio_reverb: {context} exceeds {} memory budget: {err}",
                policy.mode.key()
            ))
        }
    }
}

/// Estimate the memory footprint of one channel's algorithmic delay network.
fn estimated_algorithmic_channel_bytes(rate: u32, config: &ReverbConfig, channel_index: usize) -> u64 {
    let rate_scale = f64::from(rate) / 44_100.0;
    let size_scale = 0.7 + 0.5 * config.room_size;
    let spread = (STEREO_SPREAD as f64 * rate_scale).round() as usize;
    let offset = channel_index.saturating_mul(spread);
    let mut samples = ((config.predelay_ms / 1000.0) * f64::from(rate)).round() as u64;
    for base in COMB_DELAYS {
        let delay = (((base as f64) * size_scale * rate_scale).round() as usize)
            .saturating_add(offset)
            .max(8);
        samples = samples.saturating_add(delay as u64);
    }
    for base in ALLPASS_DELAYS {
        let delay = (((base as f64) * size_scale * rate_scale).round() as usize)
            .saturating_add(offset)
            .max(8);
        samples = samples.saturating_add(delay as u64);
    }
    for &milliseconds in &EARLY_DELAYS_MS {
        let early_size = 0.6 + 0.8 * config.room_size;
        let stretch = 1.0 + 0.06 * (channel_index.min(8) as f64);
        let delay = (((milliseconds * early_size * stretch) / 1000.0) * f64::from(rate))
            .round()
            .max(1.0) as u64;
        samples = samples.saturating_add(delay);
    }
    samples.saturating_mul(std::mem::size_of::<f64>() as u64)
}

/// Resampled frame count for an impulse response moving from `src_rate` to `dst_rate`.
fn resampled_impulse_frames(src_frames: usize, src_rate: u32, dst_rate: u32) -> usize {
    if src_frames == 0 || src_rate == 0 || dst_rate == 0 || src_rate == dst_rate {
        return src_frames;
    }
    (((src_frames as u64)
        .saturating_mul(u64::from(dst_rate))
        .saturating_add(u64::from(src_rate / 2)))
        / u64::from(src_rate))
    .max(1) as usize
}

/// The streaming reverb.
///
/// The chain holds the state of the room, so a host may feed it block after
/// block and reconfigure it between blocks. The offline operation runs the
/// same chain over a whole programme, so the live path and the file path are
/// one implementation.
#[derive(Debug, Clone)]
pub struct ReverbChain {
    rate: u32,
    channels: usize,
    config: ReverbConfig,
    rooms: Vec<StreamRoom>,
    /// The impulse response, kept so the engine can be changed later.
    impulse: Option<Vec<Vec<f64>>>,
    wet_gain: f64,
    mix: f64,
    width: f64,
    workers: usize,
    frames_in: usize,
    frames_out: usize,
    peak_in: f64,
    peak_out: f64,
    peak_wet: f64,
    /// Where the room's own signal is recorded for the measurement.
    record: Option<Vec<Vec<f64>>>,
    scratch_input: Vec<f64>,
    scratch_output: Vec<f64>,
    scratch_measured: Vec<f64>,
}

#[allow(dead_code)]
impl ReverbChain {
    /// Build the chain.
    ///
    /// The convolution engine needs the impulse response; the algorithmic
    /// engine does not. Supports mono, stereo, and multichannel programmes
    /// without forced downmixing, defaulting to multicore channel processing.
    pub fn new(
        rate: u32,
        channels: usize,
        config: &ReverbConfig,
        impulse: Option<&Soundtrack>,
    ) -> R<Self> {
        let default_workers = effective_workers(0, &crate::memory_budget::shared_system_policy());
        Self::new_with_workers(rate, channels, config, impulse, default_workers)
    }

    /// Build the chain with an explicit per-block channel worker budget.
    pub fn new_with_workers(
        rate: u32,
        channels: usize,
        config: &ReverbConfig,
        impulse: Option<&Soundtrack>,
        workers: usize,
    ) -> R<Self> {
        if rate == 0 {
            return Err("The reverb chain needs a sample rate above zero".to_string());
        }
        let channels = channels.max(1);
        let mut response: Option<Vec<Vec<f64>>> = None;
        if config.engine == Engine::Convolution {
            let impulse = impulse.ok_or_else(|| {
                "The convolution engine needs an impulse response".to_string()
            })?;
            response = Some(impulse_response_channels(impulse, rate)?);
        }
        let mut chain = Self {
            rate,
            channels,
            config: config.clone(),
            rooms: Vec::new(),
            impulse: response,
            wet_gain: 10f64.powf(config.reverb_gain_db / 20.0),
            mix: config.mix.clamp(0.0, 1.0),
            width: config.stereo_width.clamp(0.0, 1.0),
            workers: workers.max(1),
            frames_in: 0,
            frames_out: 0,
            peak_in: 0.0,
            peak_out: 0.0,
            peak_wet: 0.0,
            record: None,
            scratch_input: Vec::new(),
            scratch_output: Vec::new(),
            scratch_measured: Vec::new(),
        };
        chain.build_rooms()?;
        Ok(chain)
    }

    /// Set the worker budget used for parallel per-channel processing.
    pub fn set_workers(&mut self, workers: usize) {
        self.workers = workers.max(1);
    }

    /// The worker budget used for parallel per-channel processing.
    pub fn workers(&self) -> usize {
        self.workers
    }

    /// The configuration the chain runs.
    pub fn config(&self) -> &ReverbConfig {
        &self.config
    }

    /// The frames of delay the room holds the programme back by.
    pub fn latency_frames(&self) -> usize {
        ((self.config.predelay_ms / 1000.0) * f64::from(self.rate)).round() as usize
    }

    /// Ask the chain to record the room's own signal, so the reverberation
    /// time can be measured from it.
    pub fn record_wet(&mut self, on: bool) {
        self.record = if on {
            Some(vec![Vec::new(); self.channels])
        } else {
            None
        };
    }

    /// The room's own signal, when it was recorded.
    pub fn take_wet(&mut self) -> Option<Vec<Vec<f64>>> {
        self.record.take()
    }

    /// The loudest sample the chain has seen on the way in.
    pub fn input_peak(&self) -> f64 {
        self.peak_in
    }

    /// The loudest sample the chain has written.
    pub fn output_peak(&self) -> f64 {
        self.peak_out
    }

    /// The loudest wet sample the chain has produced.
    pub fn wet_peak(&self) -> f64 {
        self.peak_wet
    }

    /// The frames the chain has read.
    pub fn frames_in(&self) -> usize {
        self.frames_in
    }

    /// The frames the chain has written.
    pub fn frames_out(&self) -> usize {
        self.frames_out
    }

    /// Reconfigure the chain between blocks.
    ///
    /// The decay, the damping, the diffusion, the pre-delay, the low cut and
    /// the mix are all changed in place, so the room keeps ringing across the
    /// change. A change of room size alters the length of the delay lines,
    /// so the room is rebuilt and its tail starts again.
    pub fn apply(&mut self, config: &ReverbConfig) -> R<()> {
        if config.engine != self.config.engine {
            if config.engine == Engine::Convolution && self.impulse.is_none() {
                return Err(
                    "The chain was built without an impulse response, so it cannot switch to the convolution engine"
                        .to_string(),
                );
            }
            self.config = config.clone();
            self.build_rooms()?;
        } else if (config.room_size - self.config.room_size).abs() > f64::EPSILON {
            self.config = config.clone();
            self.build_rooms()?;
        } else {
            self.config = config.clone();
            self.refresh_rooms();
        }
        self.wet_gain = 10f64.powf(config.reverb_gain_db / 20.0);
        self.mix = config.mix.clamp(0.0, 1.0);
        self.width = config.stereo_width.clamp(0.0, 1.0);
        Ok(())
    }

    /// Build the rooms of the chain from the configuration.
    fn build_rooms(&mut self) -> R<()> {
        let config = self.config.clone();
        let mut rooms = Vec::with_capacity(self.channels);
        for index in 0..self.channels {
            let pre_delay = DelayLine::new(self.latency_frames());
            let taps = build_early_reflections(self.rate, &config, index);
            let early = taps
                .iter()
                .map(|(delay, _)| DelayLine::new(*delay))
                .collect::<Vec<DelayLine>>();
            let early_gains = taps.iter().map(|(_, gain)| *gain).collect::<Vec<f64>>();
            let (network, convolution) = match config.engine {
                Engine::Algorithmic => (
                    Some(build_channel(self.rate, &config, index)),
                    None,
                ),
                Engine::Convolution => {
                    let response = self.impulse.as_ref().ok_or_else(|| {
                        "The convolution engine needs an impulse response".to_string()
                    })?;
                    let source = &response[index % response.len()];
                    (None, Some(StreamConvolution::try_new(source)?))
                }
            };
            rooms.push(StreamRoom {
                pre_delay,
                early,
                early_gains,
                early_taps: if config.early_reflections {
                    diffusion_taps(config.diffusion)
                } else {
                    0
                },
                network,
                convolution,
                high_pass: HighPass::new(self.rate, config.low_cut_hz),
            });
        }
        self.rooms = rooms;
        Ok(())
    }

    /// Change the room's shape in place, keeping the tail ringing.
    fn refresh_rooms(&mut self) {
        let config = self.config.clone();
        let taps = diffusion_taps(config.diffusion);
        let latency = self.latency_frames();
        for room in &mut self.rooms {
            if let Some(network) = room.network.as_mut() {
                network.set_feedback(self.rate, config.decay_s);
                network.set_damping(config.damping);
                network.stages = diffusion_stages(config.diffusion);
            }
            room.early_taps = if config.early_reflections { taps } else { 0 };
            room.pre_delay = DelayLine::new(latency);
            room.high_pass = HighPass::new(self.rate, config.low_cut_hz);
        }
    }

    /// The room over one block of interleaved samples, written back in place.
    ///
    /// The block holds `frames` frames of `channels` channels. Independent
    /// channels execute in parallel across the chain's worker budget, then
    /// reassemble deterministically.
    pub fn process(&mut self, block: &mut [f64]) -> R<()> {
        let channels = self.channels;
        if block.len() % channels != 0 {
            return Err(format!(
                "The block of {} samples does not divide into {channels} channel frames",
                block.len()
            ));
        }
        let frames = block.len() / channels;
        self.scratch_input.clear();
        self.scratch_input.extend_from_slice(block);
        self.scratch_output.resize(block.len(), 0.0);
        self.scratch_measured.resize(block.len(), 0.0);

        let parallel_workers = self.workers.min(channels);
        if parallel_workers > 1 && frames > 0 {
            let input_slice = &self.scratch_input[..];
            let chunk_size = channels.div_ceil(parallel_workers);
            let channel_results: Vec<Vec<(usize, Vec<f64>, Vec<f64>)>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = self
                        .rooms
                        .chunks_mut(chunk_size)
                        .enumerate()
                        .map(|(group_idx, room_group)| {
                            let start_ch = group_idx * chunk_size;
                            scope.spawn(move || {
                                let mut out_group = Vec::with_capacity(room_group.len());
                                for (offset, room) in room_group.iter_mut().enumerate() {
                                    let ch = start_ch + offset;
                                    let ch_in: Vec<f64> = (0..frames)
                                        .map(|frame| input_slice[frame * channels + ch])
                                        .collect();
                                    let mut ch_out = vec![0.0f64; frames];
                                    let mut ch_meas = vec![0.0f64; frames];
                                    room.process(&ch_in, &mut ch_out, &mut ch_meas);
                                    out_group.push((ch, ch_out, ch_meas));
                                }
                                out_group
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| handle.join().unwrap_or_default())
                        .collect()
                });
            for group in channel_results {
                for (channel, output, measured) in group {
                    for frame in 0..frames {
                        self.scratch_output[frame * channels + channel] = output[frame];
                        self.scratch_measured[frame * channels + channel] = measured[frame];
                    }
                    if let Some(record) = self.record.as_mut() {
                        record[channel].extend_from_slice(&measured);
                    }
                }
            }
        } else {
            for channel in 0..channels {
                let input: Vec<f64> = (0..frames)
                    .map(|frame| self.scratch_input[frame * channels + channel])
                    .collect();
                let mut output = vec![0.0f64; frames];
                let mut measured = vec![0.0f64; frames];
                self.rooms[channel].process(&input, &mut output, &mut measured);
                for frame in 0..frames {
                    self.scratch_output[frame * channels + channel] = output[frame];
                    self.scratch_measured[frame * channels + channel] = measured[frame];
                }
                if let Some(record) = self.record.as_mut() {
                    record[channel].extend_from_slice(&measured);
                }
            }
        }

        // The width of the room, in mid and side across stereo pairs.
        apply_stereo_width_interleaved(&mut self.scratch_output, channels, frames, self.width);

        for frame in 0..frames {
            for channel in 0..channels {
                let index = frame * channels + channel;
                let dry = self.scratch_input[index];
                let wet = self.scratch_output[index] * self.wet_gain;
                let magnitude = dry.abs();
                if magnitude > self.peak_in {
                    self.peak_in = magnitude;
                }
                let wet_magnitude = wet.abs();
                if wet_magnitude > self.peak_wet {
                    self.peak_wet = wet_magnitude;
                }
                let value = (1.0 - self.mix) * dry + self.mix * wet;
                let out_magnitude = value.abs();
                if out_magnitude > self.peak_out {
                    self.peak_out = out_magnitude;
                }
                block[index] = value;
            }
        }
        self.frames_in += frames;
        self.frames_out += frames;
        Ok(())
    }

    /// The frames the room still owes after the last block.
    ///
    /// The convolution engine rings on past the programme. The algorithmic
    /// engine's tail is the silence the caller feeds it, so it owes nothing.
    pub fn tail_frames(&self) -> usize {
        self.rooms
            .first()
            .and_then(|room| room.convolution.as_ref())
            .map(|convolution| convolution.frames() - 1)
            .unwrap_or(0)
    }

    /// The tail the room still owes, written into `output`.
    pub fn flush(&mut self, output: &mut [f64]) -> usize {
        let channels = self.channels;
        if output.len() % channels != 0 {
            return 0;
        }
        let frames = output.len() / channels;
        let mut wet = vec![0.0f64; output.len()];
        let mut count = 0usize;
        let parallel_workers = self.workers.min(channels);
        if parallel_workers > 1 && frames > 0 {
            let chunk_size = channels.div_ceil(parallel_workers);
            let flushed_groups: Vec<Vec<(usize, usize, Vec<f64>, Vec<f64>)>> =
                std::thread::scope(|scope| {
                    let handles: Vec<_> = self
                        .rooms
                        .chunks_mut(chunk_size)
                        .enumerate()
                        .map(|(group_idx, room_group)| {
                            let start_ch = group_idx * chunk_size;
                            scope.spawn(move || {
                                let mut out_group = Vec::with_capacity(room_group.len());
                                for (offset, room) in room_group.iter_mut().enumerate() {
                                    let ch = start_ch + offset;
                                    let mut tail = vec![0.0f64; frames];
                                    let mut tail_measured = vec![0.0f64; frames];
                                    let written = room.flush(&mut tail, &mut tail_measured);
                                    out_group.push((ch, written, tail, tail_measured));
                                }
                                out_group
                            })
                        })
                        .collect();
                    handles
                        .into_iter()
                        .map(|handle| handle.join().unwrap_or_default())
                        .collect()
                });
            for group in flushed_groups {
                for (channel, written, tail, tail_measured) in group {
                    for frame in 0..written {
                        wet[frame * channels + channel] = tail[frame];
                    }
                    count = count.max(written);
                    if let Some(record) = self.record.as_mut() {
                        record[channel].extend_from_slice(&tail_measured[..written]);
                    }
                }
            }
        } else {
            for channel in 0..channels {
                let mut tail = vec![0.0f64; frames];
                let mut tail_measured = vec![0.0f64; frames];
                let written = self.rooms[channel].flush(&mut tail, &mut tail_measured);
                for frame in 0..written {
                    wet[frame * channels + channel] = tail[frame];
                }
                count = count.max(written);
                if let Some(record) = self.record.as_mut() {
                    record[channel].extend_from_slice(&tail_measured[..written]);
                }
            }
        }
        apply_stereo_width_interleaved(&mut wet, channels, count, self.width);
        for frame in 0..count {
            for channel in 0..channels {
                let index = frame * channels + channel;
                let value = self.mix * wet[index] * self.wet_gain;
                let magnitude = value.abs();
                if magnitude > self.peak_out {
                    self.peak_out = magnitude;
                }
                let wet_magnitude = (wet[index] * self.wet_gain).abs();
                if wet_magnitude > self.peak_wet {
                    self.peak_wet = wet_magnitude;
                }
                output[index] = value;
            }
        }
        count
    }
}

/// Resample one impulse-response channel from `src_rate` to `dst_rate` in
/// double precision using a zero-padded Blackman-windowed sinc filter.
///
/// Output samples are scaled by `src_rate / dst_rate` so the discrete-time
/// convolution transfer function (DC gain, passband gain, and room delay)
/// stays invariant across sample-rate conversions.
fn resample_impulse_channel(samples: &[f64], src_rate: u32, dst_rate: u32) -> R<Vec<f64>> {
    let src_frames = samples.len();
    if src_frames == 0 {
        return Ok(Vec::new());
    }
    if src_rate == dst_rate {
        let mut out = Vec::new();
        out.try_reserve_exact(src_frames)
            .map_err(|error| format!("Could not allocate impulse response channel: {error}"))?;
        out.extend_from_slice(samples);
        return Ok(out);
    }
    let dst_frames = resampled_impulse_frames(src_frames, src_rate, dst_rate);
    let ratio = f64::from(src_rate) / f64::from(dst_rate);
    let cutoff = (f64::from(dst_rate) / f64::from(src_rate)).min(1.0);
    let gain_scale = ratio;
    let mut out = Vec::new();
    out.try_reserve_exact(dst_frames)
        .map_err(|error| format!("Could not allocate resampled impulse response: {error}"))?;
    let half_span = RESAMPLE_HALF_TAPS as f64 + 1.0;
    for frame in 0..dst_frames {
        let center = frame as f64 * ratio;
        let base = center.floor() as isize;
        let mut acc = 0.0f64;
        let mut weight_sum = 0.0f64;
        for tap in -RESAMPLE_HALF_TAPS..=RESAMPLE_HALF_TAPS {
            let s_idx = base + tap;
            let x = s_idx as f64 - center;
            let sinc = if x.abs() < 1e-12 {
                cutoff
            } else {
                (PI * cutoff * x).sin() / (PI * x)
            };
            let norm = (x / half_span).clamp(-1.0, 1.0);
            let win = 0.42 + 0.50 * (PI * norm).cos() + 0.08 * (2.0 * PI * norm).cos();
            let w = sinc * win;
            weight_sum += w;
            if s_idx >= 0 && (s_idx as usize) < src_frames {
                acc += samples[s_idx as usize] * w;
            }
        }
        let sample = if weight_sum.abs() > 1e-12 {
            (acc / weight_sum) * gain_scale
        } else {
            0.0
        };
        out.push(sample);
    }
    Ok(out)
}

/// The channels of an impulse response, resampled to `rate` when the impulse
/// sample rate differs from the programme sample rate.
fn impulse_response_channels(impulse: &Soundtrack, rate: u32) -> R<Vec<Vec<f64>>> {
    let frames = impulse.frames();
    if frames == 0 {
        return Err("The impulse response carries no frames".to_string());
    }
    if impulse.sample_rate == 0 {
        return Err("The impulse response carries a sample rate of zero".to_string());
    }
    let channels = impulse.channels.max(1);
    let mut out = Vec::with_capacity(channels);
    for index in 0..channels {
        let raw: Vec<f64> = impulse
            .channel(index)
            .into_iter()
            .map(f64::from)
            .collect();
        out.push(resample_impulse_channel(&raw, impulse.sample_rate, rate)?);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// The live room
// ---------------------------------------------------------------------------

/// What the live room did.
#[derive(Debug, Clone)]
pub struct MonitorReport {
    pub backend: String,
    pub hardware_active: bool,
    pub samples_written: u64,
    pub sample_rate: u32,
    pub channels: usize,
    pub frames_in: u64,
    pub frames_out: u64,
    pub latency_frames: usize,
    pub duration_seconds: f64,
    pub peak_dbfs: f64,
    pub resource_mode: String,
    pub channel_workers: usize,
    pub memory_budget_bytes: u64,
    pub config: ReverbConfig,
}

impl MonitorReport {
    /// The report as the JSON document the operation writes.
    pub fn to_json(&self) -> Value {
        json!({
            "backend": self.backend,
            "hardware_active": self.hardware_active,
            "samples_written": self.samples_written,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames_in": self.frames_in,
            "frames_out": self.frames_out,
            "latency_frames": self.latency_frames,
            "duration_seconds": self.duration_seconds,
            "peak_dbfs": self.peak_dbfs,
            "resource_mode": self.resource_mode,
            "channel_workers": self.channel_workers,
            "memory_budget_bytes": self.memory_budget_bytes,
            "engine": self.config.engine.name(),
            "room": self.config.room.name(),
            "room_size": self.config.room_size,
            "decay_s": self.config.decay_s,
            "damping": self.config.damping,
            "diffusion": self.config.diffusion,
            "predelay_ms": self.config.predelay_ms,
            "mix": self.config.mix,
            "reverb_gain_db": self.config.reverb_gain_db,
            "low_cut_hz": self.config.low_cut_hz,
            "stereo_width": self.config.stereo_width,
            "early_reflections": self.config.early_reflections,
        })
    }
}

/// The live room.
///
/// The monitor owns the chain and the product's native output sink, so a host
/// may feed it the programme as it arrives and hear the room on it. The
/// chain is the one the file path runs, so what is heard is what is written.
///
/// The room is reconfigured between blocks, so the decay, the damping, the
/// diffusion, the pre-delay, the stereo width and the mix are all live.
pub struct ReverbMonitor {
    chain: ReverbChain,
    sink: AudioOutputSink,
    rate: u32,
    channels: usize,
    pcm: Vec<i16>,
    _lease: Option<DispatchLease>,
    resource_mode: String,
    channel_workers: usize,
    memory_budget_bytes: u64,
    peak: f64,
    owned: Vec<String>,
}

#[allow(dead_code)]
impl ReverbMonitor {
    /// Open a live room using the process's active resource policy.
    ///
    /// The sink opens the native device when hardware is available and falls
    /// back to an honest headless monitor when it is not, so a live room
    /// never fails for want of a sound card; the receipt reports which
    /// backend took the sound.
    pub fn new(
        rate: u32,
        channels: usize,
        config: &ReverbConfig,
        impulse: Option<&Soundtrack>,
        allow_hardware: bool,
    ) -> R<Self> {
        let policy = crate::memory_budget::shared_system_policy();
        Self::new_with_policy(rate, channels, config, impulse, allow_hardware, &policy, 0)
    }

    /// Open a live room governed by an explicit per-request `policy` and
    /// `workers` budget without mutating global resource-mode state.
    pub fn new_with_policy(
        rate: u32,
        channels: usize,
        config: &ReverbConfig,
        impulse: Option<&Soundtrack>,
        allow_hardware: bool,
        policy: &BudgetPolicy,
        workers: usize,
    ) -> R<Self> {
        let channels = channels.max(1);
        if channels > usize::from(u16::MAX) {
            return Err(format!(
                "The live room cannot monitor {channels} channels (maximum is {})",
                u16::MAX
            ));
        }
        let channel_workers = effective_workers(workers, policy).clamp(1, channels);
        let pcm_cap = MONITOR_CHUNK_FRAMES
            .checked_mul(channels)
            .ok_or_else(|| "Live room PCM chunk size overflow".to_string())?;
        let pcm_bytes = (pcm_cap as u64)
            .checked_mul(std::mem::size_of::<i16>() as u64)
            .ok_or_else(|| "Live room PCM byte count overflow".to_string())?;
        let scratch_bytes = (pcm_cap as u64)
            .checked_mul(3 * std::mem::size_of::<f64>() as u64)
            .ok_or_else(|| "Live room scratch byte count overflow".to_string())?;
        let chain_bytes = estimate_chain_bytes(rate, channels, config, impulse)?;
        let total_bytes = pcm_bytes
            .checked_add(scratch_bytes)
            .and_then(|v| v.checked_add(chain_bytes))
            .ok_or_else(|| "Live room memory accounting overflow".to_string())?;
        let lease = reserve_for_policy(policy, total_bytes, "live reverb monitor")?;
        let chain = ReverbChain::new_with_workers(rate, channels, config, impulse, channel_workers)?;
        let sink = AudioOutputSink::open(rate, allow_hardware);
        let owned = named_fields(config);
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(pcm_cap)
            .map_err(|error| format!("Could not allocate the live room PCM chunk: {error}"))?;
        Ok(Self {
            chain,
            sink,
            rate,
            channels,
            pcm,
            _lease: lease,
            resource_mode: policy.mode.key().to_string(),
            channel_workers,
            memory_budget_bytes: total_bytes,
            peak: 0.0,
            owned,
        })
    }

    /// The configuration the room runs at.
    pub fn config(&self) -> &ReverbConfig {
        self.chain.config()
    }

    /// Reconfigure the room between blocks, without stopping the tail.
    pub fn apply(&mut self, config: &ReverbConfig) -> R<()> {
        self.chain.apply(config)
    }

    /// Run one block of the programme through the room and write it out.
    ///
    /// The block holds interleaved samples, `channels` to a frame. The room's
    /// output is written back into the block and on to the sink.
    pub fn push(&mut self, block: &mut [f64]) -> R<usize> {
        let channels = self.channels;
        if block.len() % channels != 0 {
            return Err(format!(
                "The block of {} samples does not divide into {channels} channel frames",
                block.len()
            ));
        }
        let frames = block.len() / channels;
        self.chain.process(block)?;
        self.write(block, frames);
        Ok(frames)
    }

    /// Flush the tail of the room and report what was heard.
    pub fn finish(&mut self) -> R<MonitorReport> {
        let tail = self.chain.tail_frames();
        if tail > 0 {
            let chunk = MONITOR_CHUNK_FRAMES.min(tail);
            let mut block = try_vec_zeroed(chunk * self.channels, "live monitor flush chunk")?;
            let mut written = 0usize;
            while written < tail {
                let want = chunk.min(tail - written);
                let flushed = self.chain.flush(&mut block[..want * self.channels]);
                if flushed == 0 {
                    break;
                }
                self.write(&block[..flushed * self.channels], flushed);
                written += flushed;
            }
        }
        let stats = self.sink.stats();
        Ok(MonitorReport {
            backend: stats.backend,
            hardware_active: stats.hardware_active,
            samples_written: stats.samples_written,
            sample_rate: self.rate,
            channels: self.channels,
            frames_in: self.chain.frames_in() as u64,
            frames_out: self.chain.frames_out() as u64,
            latency_frames: self.chain.latency_frames(),
            duration_seconds: self.chain.frames_in() as f64 / f64::from(self.rate).max(1.0),
            peak_dbfs: peak_dbfs(self.peak),
            resource_mode: self.resource_mode.clone(),
            channel_workers: self.channel_workers,
            memory_budget_bytes: self.memory_budget_bytes,
            config: self.chain.config().clone(),
        })
    }

    /// Write a block of the room's output to the sink, in bounded chunks.
    fn write(&mut self, block: &[f64], frames: usize) {
        let channels = self.channels;
        let mut start = 0usize;
        while start < frames {
            let end = (start + MONITOR_CHUNK_FRAMES).min(frames);
            self.pcm.clear();
            for frame in start..end {
                for channel in 0..channels {
                    let value = block[frame * channels + channel].clamp(-1.0, 1.0);
                    if value.abs() > self.peak {
                        self.peak = value.abs();
                    }
                    self.pcm.push((value * 32767.0).round() as i16);
                }
            }
            self.sink
                .write_pcm_i16(&self.pcm, self.rate, channels as u16);
            start = end;
        }
    }
}

// ---------------------------------------------------------------------------
// The fast Fourier transform
// ---------------------------------------------------------------------------

/// A radix-2 transform of a complex signal, in place.
///
/// The length must be a power of two. The inverse pass divides by the length
/// so the pair round-trips.
fn fft(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
    debug_assert_eq!(n, im.len());
    debug_assert!(n.is_power_of_two());
    if n < 2 {
        return;
    }
    let mut j = 0usize;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 {
            j ^= bit;
            bit >>= 1;
        }
        j |= bit;
        if i < j {
            re.swap(i, j);
            im.swap(i, j);
        }
    }
    let sign = if inverse { 1.0 } else { -1.0 };
    let mut len = 2usize;
    while len <= n {
        let angle = sign * 2.0 * PI / len as f64;
        let (step_re, step_im) = (angle.cos(), angle.sin());
        let mut start = 0usize;
        while start < n {
            let (mut w_re, mut w_im) = (1.0f64, 0.0f64);
            for offset in 0..len / 2 {
                let even = start + offset;
                let odd = even + len / 2;
                let (a_re, a_im) = (re[even], im[even]);
                let (b_re, b_im) = (re[odd], im[odd]);
                let t_re = b_re * w_re - b_im * w_im;
                let t_im = b_re * w_im + b_im * w_re;
                re[even] = a_re + t_re;
                im[even] = a_im + t_im;
                re[odd] = a_re - t_re;
                im[odd] = a_im - t_im;
                let next_re = w_re * step_re - w_im * step_im;
                w_im = w_re * step_im + w_im * step_re;
                w_re = next_re;
            }
            start += len;
        }
        len <<= 1;
    }
    if inverse {
        let scale = 1.0 / n as f64;
        for index in 0..n {
            re[index] *= scale;
            im[index] *= scale;
        }
    }
}

// ---------------------------------------------------------------------------
// The filters that shape the wet signal
// ---------------------------------------------------------------------------

/// The peak of a set of channels.
fn peak(channels: &[Vec<f64>]) -> f64 {
    let mut peak = 0.0f64;
    for channel in channels {
        for value in channel {
            let magnitude = value.abs();
            if magnitude > peak {
                peak = magnitude;
            }
        }
    }
    peak
}

/// The peak of a soundtrack, in decibels below full scale.
fn peak_dbfs(value: f64) -> f64 {
    if value <= 0.0 {
        return -120.0;
    }
    20.0 * value.log10()
}

/// Compute reverberation time from a precomputed RMS envelope over `window`-frame slices.
fn measure_rt60_from_envelope(envelope: &[f64], window: usize, rate: u32) -> Option<f64> {
    if envelope.len() < 4 || window == 0 || rate == 0 {
        return None;
    }
    let loudest = envelope.iter().cloned().fold(0.0f64, f64::max);
    if loudest <= 0.0 {
        return None;
    }
    let floor = loudest * 10f64.powf(-MEASURE_FALL_DB / 20.0);
    let peak_index = envelope
        .iter()
        .position(|value| *value >= loudest)
        .unwrap_or(0);
    let mut last = None;
    for (index, value) in envelope.iter().enumerate().skip(peak_index) {
        if *value >= floor {
            last = Some(index);
        }
    }
    let last = last?;
    if last <= peak_index {
        return None;
    }
    let window_seconds = window as f64 / f64::from(rate);
    let crossing = if last + 1 < envelope.len() {
        let above = envelope[last];
        let below = envelope[last + 1];
        if above > below && below < floor {
            let fraction = (above - floor) / (above - below);
            (last as f64 + fraction) * window_seconds
        } else {
            (last as f64 + 1.0) * window_seconds
        }
    } else {
        (last as f64 + 1.0) * window_seconds
    };
    let peak_time = (peak_index as f64 + 0.5) * window_seconds;
    let measured = crossing - peak_time;
    if measured > 0.0 {
        Some(measured)
    } else {
        None
    }
}

/// Estimate the host memory footprint of a `ReverbChain` for `channels` channels.
fn estimate_chain_bytes(
    rate: u32,
    channels: usize,
    config: &ReverbConfig,
    impulse: Option<&Soundtrack>,
) -> R<u64> {
    match config.engine {
        Engine::Algorithmic => {
            let mut total = 0u64;
            for ch in 0..channels {
                total = total
                    .checked_add(estimated_algorithmic_channel_bytes(rate, config, ch))
                    .ok_or_else(|| "Reverb chain memory accounting overflow".to_string())?;
            }
            Ok(total)
        }
        Engine::Convolution => {
            let impulse = impulse.ok_or_else(|| {
                "The convolution engine needs an impulse response".to_string()
            })?;
            let src_frames = impulse.frames();
            if src_frames == 0 {
                return Err("The impulse response carries no frames".to_string());
            }
            if impulse.sample_rate == 0 {
                return Err("The impulse response carries a sample rate of zero".to_string());
            }
            let resampled_frames = resampled_impulse_frames(src_frames, impulse.sample_rate, rate);
            let ir_channels = impulse.channels.max(1);
            let ir_storage = (ir_channels as u64)
                .checked_mul(resampled_frames as u64)
                .and_then(|v| v.checked_mul(std::mem::size_of::<f64>() as u64))
                .ok_or_else(|| "Impulse response memory accounting overflow".to_string())?;
            let conv_per_ch = StreamConvolution::estimated_bytes(resampled_frames);
            let conv_all = (channels as u64)
                .checked_mul(conv_per_ch)
                .ok_or_else(|| "Convolution memory accounting overflow".to_string())?;
            ir_storage
                .checked_add(conv_all)
                .ok_or_else(|| "Convolution total memory accounting overflow".to_string())
        }
    }
}

// ---------------------------------------------------------------------------
// The engine the operation runs
// ---------------------------------------------------------------------------

/// Apply the configured room to one programme using the process's active
/// resource policy and multicore CPU baseline.
///
/// The programme keeps its native channel count (mono, stereo, or
/// multichannel) without forced downmixing.
#[allow(dead_code)]
pub fn apply(
    track: &Soundtrack,
    config: &ReverbConfig,
    impulse: Option<&Soundtrack>,
) -> R<(Soundtrack, ReverbReport)> {
    let policy = crate::memory_budget::shared_system_policy();
    let workers = effective_workers(0, &policy);
    apply_with_policy(track, config, impulse, &policy, workers)
}

/// Apply the configured room to one programme under an explicit R16
/// `BudgetPolicy` and `workers` budget without mutating global resource-mode
/// state.
pub fn apply_with_policy(
    track: &Soundtrack,
    config: &ReverbConfig,
    impulse: Option<&Soundtrack>,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<(Soundtrack, ReverbReport)> {
    let rate = track.sample_rate;
    if rate == 0 {
        return Err("The audio track carries a sample rate of zero".to_string());
    }
    let channels = track.channels.max(1);
    let frames = track.frames();
    if frames == 0 {
        return Err("The audio track carries no frames".to_string());
    }

    let predelay = ((config.predelay_ms / 1000.0) * f64::from(rate)).round() as usize;
    let decay_tail = ((config.decay_s * 1.3 + 0.1) * f64::from(rate)).round() as usize;
    let fed = frames
        .checked_add(predelay)
        .and_then(|v| {
            v.checked_add(match config.engine {
                Engine::Algorithmic => decay_tail,
                Engine::Convolution => 0,
            })
        })
        .ok_or_else(|| "Reverb frame count overflow".to_string())?;
    let expected_tail = match config.engine {
        Engine::Algorithmic => 0,
        Engine::Convolution => {
            let imp = impulse.ok_or_else(|| {
                "The convolution engine needs an impulse response".to_string()
            })?;
            if imp.frames() == 0 {
                return Err("The impulse response carries no frames".to_string());
            }
            if imp.sample_rate == 0 {
                return Err("The impulse response carries a sample rate of zero".to_string());
            }
            resampled_impulse_frames(imp.frames(), imp.sample_rate, rate).saturating_sub(1)
        }
    };
    let out_frames = fed
        .checked_add(expected_tail)
        .ok_or_else(|| "Reverb output frame count overflow".to_string())?;

    // Reserve the full offline working set in the R16 memory budget before
    // allocating convolution spectra, mixed buffers, or the output delivery.
    let chain_bytes = estimate_chain_bytes(rate, channels, config, impulse)?;
    let out_samples_count = out_frames
        .checked_mul(channels)
        .ok_or_else(|| "Reverb output sample count overflow".to_string())?;
    let mixed_bytes = (out_samples_count as u64)
        .checked_mul(std::mem::size_of::<f64>() as u64)
        .ok_or_else(|| "Reverb mixed buffer byte count overflow".to_string())?;
    let output_bytes = (out_samples_count as u64)
        .checked_mul(std::mem::size_of::<f32>() as u64)
        .ok_or_else(|| "Reverb output buffer byte count overflow".to_string())?;
    let chunk_scratch_bytes = (channels as u64)
        .checked_mul(STREAM_CHUNK_FRAMES as u64)
        .and_then(|v| v.checked_mul(3 * std::mem::size_of::<f64>() as u64))
        .ok_or_else(|| "Reverb chunk scratch byte count overflow".to_string())?;
    let working_bytes = chain_bytes
        .checked_add(mixed_bytes)
        .and_then(|v| v.checked_add(output_bytes))
        .and_then(|v| v.checked_add(chunk_scratch_bytes))
        .ok_or_else(|| "Reverb working-set byte count overflow".to_string())?;
    let _lease = reserve_for_policy(policy, working_bytes, "offline reverb render")?;

    let channel_workers = workers.max(1).clamp(1, channels);
    let mut chain = ReverbChain::new_with_workers(rate, channels, config, impulse, channel_workers)?;
    let tail = chain.tail_frames();
    debug_assert_eq!(tail, expected_tail);

    let mut mixed: Vec<Vec<f64>> = Vec::with_capacity(channels);
    for _ in 0..channels {
        mixed.push(try_vec_zeroed(out_frames, "reverb mixed channel buffer")?);
    }

    let window = ((MEASURE_WINDOW_SECONDS * f64::from(rate)).round() as usize).max(1);
    let num_windows = out_frames / window;
    let mut window_sq: Vec<Vec<f64>> = (0..channels)
        .map(|_| vec![0.0f64; num_windows])
        .collect();

    // Process independent channels in parallel across `channel_workers`
    // threads using the exact same `StreamRoom` chunked path as `ReverbChain`,
    // then assemble deterministically.
    let src_samples = &track.samples[..];
    let run_channel = |ch: usize, room: &mut StreamRoom, out_ch: &mut [f64], win_sq: &mut [f64]| {
        let mut in_chunk = vec![0.0f64; STREAM_CHUNK_FRAMES];
        let mut wet_chunk = vec![0.0f64; STREAM_CHUNK_FRAMES];
        let mut meas_chunk = vec![0.0f64; STREAM_CHUNK_FRAMES];
        let mut position = 0usize;
        while position < fed {
            let count = STREAM_CHUNK_FRAMES.min(fed - position);
            for frame in 0..count {
                let src_frame = position + frame;
                in_chunk[frame] = if src_frame < frames {
                    f64::from(src_samples[src_frame * channels + ch])
                } else {
                    0.0
                };
            }
            room.process(
                &in_chunk[..count],
                &mut wet_chunk[..count],
                &mut meas_chunk[..count],
            );
            out_ch[position..position + count].copy_from_slice(&wet_chunk[..count]);
            for frame in 0..count {
                let abs_frame = position + frame;
                let w = abs_frame / window;
                if w < num_windows {
                    let m = meas_chunk[frame];
                    win_sq[w] += m * m;
                }
            }
            position += count;
        }
        if tail > 0 {
            let mut written = 0usize;
            while written < tail {
                let want = STREAM_CHUNK_FRAMES.min(tail - written);
                let flushed = room.flush(&mut wet_chunk[..want], &mut meas_chunk[..want]);
                if flushed == 0 {
                    break;
                }
                let start = fed + written;
                out_ch[start..start + flushed].copy_from_slice(&wet_chunk[..flushed]);
                for frame in 0..flushed {
                    let abs_frame = start + frame;
                    let w = abs_frame / window;
                    if w < num_windows {
                        let m = meas_chunk[frame];
                        win_sq[w] += m * m;
                    }
                }
                written += flushed;
            }
        }
    };

    if channel_workers > 1 {
        let chunk_size = channels.div_ceil(channel_workers);
        std::thread::scope(|scope| {
            let handles: Vec<_> = chain
                .rooms
                .chunks_mut(chunk_size)
                .zip(mixed.chunks_mut(chunk_size))
                .zip(window_sq.chunks_mut(chunk_size))
                .enumerate()
                .map(|(group_idx, ((room_group, out_group), win_group))| {
                    let start_ch = group_idx * chunk_size;
                    scope.spawn(move || {
                        for (offset, ((room, out_ch), win_sq)) in room_group
                            .iter_mut()
                            .zip(out_group.iter_mut())
                            .zip(win_group.iter_mut())
                            .enumerate()
                        {
                            run_channel(start_ch + offset, room, out_ch, win_sq);
                        }
                    })
                })
                .collect();
            for handle in handles {
                let _ = handle.join();
            }
        });
    } else {
        for ch in 0..channels {
            run_channel(ch, &mut chain.rooms[ch], &mut mixed[ch], &mut window_sq[ch]);
        }
    }

    let mut envelope = Vec::with_capacity(num_windows);
    let denom = (window * channels).max(1) as f64;
    for w in 0..num_windows {
        let mut sum = 0.0f64;
        for ch_win in &window_sq {
            sum += ch_win[w];
        }
        envelope.push((sum / denom).sqrt());
    }
    let measured_rt60_s = measure_rt60_from_envelope(&envelope, window, rate);

    let width = config.stereo_width.clamp(0.0, 1.0);
    apply_stereo_width_planar(&mut mixed, width);

    let wet_gain = 10f64.powf(config.reverb_gain_db / 20.0);
    let mix = config.mix.clamp(0.0, 1.0);
    let mut peak_in = 0.0f64;
    let mut peak_wet = 0.0f64;
    let mut peak_out = 0.0f64;
    for frame in 0..out_frames {
        for ch in 0..channels {
            let dry = if frame < frames {
                f64::from(src_samples[frame * channels + ch])
            } else {
                0.0
            };
            let dry_abs = dry.abs();
            if dry_abs > peak_in {
                peak_in = dry_abs;
            }
            let wet = mixed[ch][frame] * wet_gain;
            let wet_abs = wet.abs();
            if wet_abs > peak_wet {
                peak_wet = wet_abs;
            }
            let value = if frame < fed {
                (1.0 - mix) * dry + mix * wet
            } else {
                mix * wet
            };
            let out_abs = value.abs();
            if out_abs > peak_out {
                peak_out = out_abs;
            }
            mixed[ch][frame] = value;
        }
    }

    let ceiling = 10f64.powf(config.peak_ceiling_db / 20.0);
    let ceiling_trim_db = if peak_out > ceiling && peak_out > 0.0 {
        let trim = ceiling / peak_out;
        for channel in &mut mixed {
            for value in channel.iter_mut() {
                *value *= trim;
            }
        }
        20.0 * trim.log10()
    } else {
        0.0
    };

    let mut samples = Vec::new();
    samples
        .try_reserve_exact(out_samples_count)
        .map_err(|error| format!("Could not allocate reverb output delivery: {error}"))?;
    for frame in 0..out_frames {
        for channel in &mixed {
            samples.push(channel[frame] as f32);
        }
    }
    let mut output = Soundtrack::new(rate, channels, samples);
    output.language = track.language;
    output.name = track.name.clone();
    output.source_pcm_bits = track.source_pcm_bits;
    output.source_pcm_float = track.source_pcm_float;

    let report = ReverbReport {
        engine: config.engine.name().to_string(),
        room: config.room.name().to_string(),
        room_size: config.room_size,
        decay_s: config.decay_s,
        damping: config.damping,
        predelay_ms: config.predelay_ms,
        diffusion: config.diffusion,
        mix,
        reverb_gain_db: config.reverb_gain_db,
        low_cut_hz: config.low_cut_hz,
        stereo_width: config.stereo_width,
        early_reflections: config.early_reflections,
        peak_ceiling_db: config.peak_ceiling_db,
        channels,
        sample_rate: rate,
        input_frames: frames,
        output_frames: out_frames,
        tail_frames: out_frames.saturating_sub(frames),
        tail_seconds: out_frames.saturating_sub(frames) as f64 / f64::from(rate),
        decay_tail_frames: decay_tail,
        input_peak_dbfs: peak_dbfs(peak_in),
        output_peak_dbfs: peak_dbfs(peak(&mixed)),
        wet_peak_dbfs: peak_dbfs(peak_wet),
        measured_rt60_s,
        ceiling_trim_db,
        impulse_response: None,
        resource_mode: policy.mode.key().to_string(),
        channel_workers,
        memory_budget_bytes: working_bytes,
    };
    Ok((output, report))
}

// ---------------------------------------------------------------------------
// The request
// ---------------------------------------------------------------------------

/// The field a request carries as text, when it carries one.
fn text_of(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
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
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                Ok(Some(value))
            } else if let Some(value) = number.as_i64() {
                if value < 0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else {
                    Ok(Some(value as u64))
                }
            } else if let Some(value) = number.as_f64() {
                if !value.is_finite() {
                    Err(format!("{key} carries a number that is not finite"))
                } else if value < 0.0 {
                    Err(format!("{key} carries {value}, which is negative"))
                } else if value.fract() != 0.0 {
                    Err(format!("{key} carries {value}, which is not a whole number"))
                } else {
                    Ok(Some(value as u64))
                }
            } else {
                Err(format!("{key} carries a number that is not finite"))
            }
        }
        Some(value) => Err(format!("{key} carries {value}, which is not a number")),
    }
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
        "Unknown audio_reverb field {}. It reads {}.",
        unknown.join(", "),
        FIELDS.join(", ")
    ))
}

/// Refuse a path that climbs out of its own directory, so a request cannot
/// reach outside the tree it names.
fn refuse_traversal(path: &Path, subject: &str) -> R<()> {
    crate::audio_io::refuse_parent_dir_segments(path, subject)
}

/// Refuse a number outside the range the engine accepts.
fn number_in_range(value: f64, key: &str, low: f64, high: f64) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{key} carries a number that is not finite"));
    }
    if value < low || value > high {
        return Err(format!(
            "{key} carries {value}, which is outside the range {low} to {high}"
        ));
    }
    Ok(value)
}

/// Read the room a request names into a complete configuration.
fn config_of(input: &Value) -> R<ReverbConfig> {
    let engine = match text_of(input, "engine")? {
        Some(text) => Engine::parse(&text).ok_or_else(|| {
            format!("Unknown engine {text:?}. It reads algorithmic, convolution.")
        })?,
        None => Engine::Algorithmic,
    };
    let room = match text_of(input, "room")? {
        Some(text) => Room::parse(&text).ok_or_else(|| {
            format!(
                "Unknown room {text:?}. It reads {}.",
                Room::ALL
                    .iter()
                    .map(|room| room.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?,
        None => Room::Hall,
    };
    let acoustics = room.acoustics();

    let mut config = ReverbConfig {
        engine,
        room,
        room_size: acoustics.size,
        decay_s: acoustics.decay_s,
        damping: acoustics.damping,
        predelay_ms: acoustics.predelay_ms,
        ..ReverbConfig::default()
    };
    if let Some(value) = number_of(input, "room_size")? {
        config.room_size = number_in_range(value, "room_size", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "decay_s")? {
        config.decay_s = number_in_range(value, "decay_s", 0.1, 20.0)?;
    }
    if let Some(value) = number_of(input, "damping")? {
        config.damping = number_in_range(value, "damping", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "diffusion")? {
        config.diffusion = number_in_range(value, "diffusion", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "predelay_ms")? {
        config.predelay_ms = number_in_range(value, "predelay_ms", 0.0, 500.0)?;
    }
    if let Some(value) = number_of(input, "mix")? {
        config.mix = number_in_range(value, "mix", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "reverb_gain_db")? {
        config.reverb_gain_db = number_in_range(value, "reverb_gain_db", -60.0, 24.0)?;
    }
    if let Some(value) = number_of(input, "low_cut_hz")? {
        config.low_cut_hz = number_in_range(value, "low_cut_hz", 0.0, 20_000.0)?;
    }
    if let Some(value) = number_of(input, "stereo_width")? {
        config.stereo_width = number_in_range(value, "stereo_width", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "peak_ceiling_db")? {
        config.peak_ceiling_db = number_in_range(value, "peak_ceiling_db", -60.0, 0.0)?;
    }
    config.early_reflections = flag_of(input, "early_reflections", true)?;
    Ok(config)
}

/// The room as the request fields that describe it.
fn config_to_map(config: &ReverbConfig) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("engine".into(), json!(config.engine.name()));
    map.insert("room".into(), json!(config.room.name()));
    map.insert("room_size".into(), json!(config.room_size));
    map.insert("decay_s".into(), json!(config.decay_s));
    map.insert("damping".into(), json!(config.damping));
    map.insert("diffusion".into(), json!(config.diffusion));
    map.insert("predelay_ms".into(), json!(config.predelay_ms));
    map.insert("mix".into(), json!(config.mix));
    map.insert("reverb_gain_db".into(), json!(config.reverb_gain_db));
    map.insert("low_cut_hz".into(), json!(config.low_cut_hz));
    map.insert("stereo_width".into(), json!(config.stereo_width));
    map.insert("early_reflections".into(), json!(config.early_reflections));
    map.insert("peak_ceiling_db".into(), json!(config.peak_ceiling_db));
    map
}

/// The room the settings panel holds, or nothing when it holds none.
///
/// The panel holds no room until the user saves one, so the row the program
/// ships with is not a room the user chose and never stands against a
/// request.
fn saved_row() -> Map<String, Value> {
    let Ok(settings) = crate::engine_cli::runtime_settings() else {
        return Map::new();
    };
    let Ok((saved, origin)) = settings.get_with_origin("audio_reverb") else {
        return Map::new();
    };
    if origin == crate::settings_registry::Origin::BuiltInDefault {
        return Map::new();
    }
    let Some(text) = saved.as_text() else {
        return Map::new();
    };
    crate::engine_cli::operation_defaults("audio_reverb", text).unwrap_or_default()
}

/// The room the program ships with.
fn built_in_row() -> Map<String, Value> {
    crate::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "audio_reverb")
        .and_then(|(_, _, defaults)| serde_json::from_str(defaults).ok())
        .unwrap_or_default()
}

/// The fields the request named itself.
///
/// The panel's row over the row the program ships with is the room the
/// request would have run without the caller's own words, so every field
/// where the request's configuration differs from it was named by the
/// caller, and the caller keeps it.
fn named_fields(config: &ReverbConfig) -> Vec<String> {
    let mut reference_input = built_in_row();
    for (key, value) in saved_row() {
        reference_input.insert(key, value);
    }
    let Ok(reference) = config_of(&Value::Object(reference_input)) else {
        return Vec::new();
    };
    let mine = config_to_map(config);
    let theirs = config_to_map(&reference);
    CONFIG_FIELDS
        .iter()
        .filter(|field| mine.get(**field) != theirs.get(**field))
        .map(|field| (**field).to_owned())
        .collect()
}

/// The room the settings panel holds, read over the room the request named.
///
/// The live room reads it between blocks, so a room changed in the panel
/// while a programme plays takes effect at once and the tail keeps ringing.
/// A field the request named is the request's to decide and keeps its value.
fn panel_room(base: &ReverbConfig, owned: &[String]) -> Option<ReverbConfig> {
    let saved = saved_row();
    if saved.is_empty() {
        return None;
    }
    let mut input = config_to_map(base);
    let mut room = base.room;
    for (key, value) in &saved {
        if !CONFIG_FIELDS.contains(&key.as_str()) {
            continue;
        }
        if owned.iter().any(|field| field == key) {
            continue;
        }
        if key == "room" {
            if let Some(named) = value.as_str().and_then(Room::parse) {
                room = named;
            }
        }
        input.insert(key.clone(), value.clone());
    }
    if room != base.room {
        // The new room brings its own figures, so the old room's are dropped
        // unless the panel or the request named them.
        for field in ["room_size", "decay_s", "damping", "predelay_ms"] {
            if saved.contains_key(field) || owned.iter().any(|name| name == field) {
                continue;
            }
            input.remove(field);
        }
    }
    config_of(&Value::Object(input)).ok()
}

/// Read the request into a complete configuration.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;

    let action = match text_of(input, "action")? {
        Some(text) => Action::parse(&text).ok_or_else(|| {
            format!(
                "Unknown action {text:?}. It reads {}.",
                Action::ALL
                    .iter()
                    .map(|action| action.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?,
        None => Action::Render,
    };

    let config = config_of(input)?;

    let impulse_response = path_of(input, "impulse_response")?;
    if config.engine == Engine::Convolution && impulse_response.is_none() {
        return Err(
            "The convolution engine needs an impulse response; name one with `impulse_response`"
                .to_string(),
        );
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

    let format = text_of(input, "format")?;
    let resolved_format = match format.as_deref() {
        Some(raw) => AudioFormat::parse_option(raw)?,
        None => None,
    };
    let name_template = text_of(input, "name_template")?.unwrap_or_else(|| "{name}".to_owned());
    let bitrate_kbps = count_of(input, "bitrate_kbps")?.unwrap_or(192) as u32;
    let workers = match count_of(input, "workers")? {
        Some(value) => usize::try_from(value)
            .map_err(|_| format!("workers carries {value}, which exceeds host addressable range"))?,
        None => 0,
    };
    let resource_mode = match text_of(input, "resource_mode")? {
        None => None,
        Some(raw) => match raw.trim().to_ascii_lowercase().as_str() {
            "" | "auto" => None,
            "standard" => Some(ResourceMode::Standard),
            "performance" => Some(ResourceMode::Performance),
            "yolo" => Some(ResourceMode::Yolo),
            _ => {
                return Err(format!(
                    "Unknown resource_mode {raw:?}. It reads auto, standard, performance, yolo."
                ))
            }
        },
    };
    let track = match count_of(input, "track")? {
        Some(value) => Some(value as usize),
        None => None,
    };

    Ok(Request {
        action,
        sources,
        output,
        output_directory,
        report: path_of(input, "report")?,
        name_template,
        impulse_response,
        config,
        track,
        downmix: flag_of(input, "downmix", false)?,
        format,
        resolved_format,
        bitrate_kbps,
        overwrite: flag_of(input, "overwrite", false)?,
        strip_metadata: flag_of(input, "strip_metadata", false)?,
        hardware: flag_of(input, "hardware", true)?,
        workers,
        resource_mode,
    })
}

/// The output path of one source.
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
    let extension = request
        .resolved_format
        .map(|format| format.extension())
        .unwrap_or_else(|| {
            source
                .extension()
                .and_then(|value| value.to_str())
                .unwrap_or("wav")
        });
    let name = request.name_template.replace("{name}", stem);
    if name.is_empty() || name.contains('/') || name.contains('\\') || name.contains("..") {
        return Err(format!(
            "the name template renders {name:?} for {}, which is not one file name",
            source.display()
        ));
    }
    Ok(directory.join(format!("{name}.{extension}")))
}

/// Write the report as one JSON document.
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
                .map_err(|error| format!("Cannot create the report directory: {error}"))?;
        }
    }
    let bytes = serde_json::to_vec_pretty(document).map_err(|error| error.to_string())?;
    std::fs::write(path, bytes).map_err(|error| format!("Cannot write the report: {error}"))?;
    Ok(())
}

/// Fold a programme with more than two channels down to stereo.
fn fold_to_stereo(track: &Soundtrack) -> Soundtrack {
    if track.channels <= 2 {
        return track.clone();
    }
    let frames = track.frames();
    let mut samples = Vec::with_capacity(frames * 2);
    for frame in 0..frames {
        let mut sum = 0.0f32;
        for channel in 0..track.channels {
            sum += track.samples[frame * track.channels + channel];
        }
        let value = sum / track.channels as f32;
        samples.push(value);
        samples.push(value);
    }
    let mut folded = Soundtrack::new(track.sample_rate, 2, samples);
    folded.language = track.language;
    folded.name = track.name.clone();
    folded.source_pcm_bits = track.source_pcm_bits;
    folded.source_pcm_float = track.source_pcm_float;
    folded
}

/// Read the impulse response the request names.
fn read_impulse(path: &Path) -> R<Soundtrack> {
    refuse_traversal(path, "impulse_response")?;
    let program = audio_io::read_media(path)?;
    let mut tracks = program.audio;
    if tracks.is_empty() {
        return Err(format!(
            "{} carries no decodable audio track",
            path.display()
        ));
    }
    let track = tracks.remove(0);
    if track.frames() == 0 {
        return Err(format!("{} carries no audio frames", path.display()));
    }
    Ok(track)
}

/// Reverb one source and write the delivery.
fn process_source(
    source: &Path,
    output: &Path,
    request: &Request,
    impulse: Option<&Soundtrack>,
    policy: &BudgetPolicy,
    channel_workers: usize,
) -> R<(Value, ReverbReport)> {
    refuse_traversal(source, "source")?;
    refuse_traversal(output, "output")?;
    if output.exists() && !request.overwrite {
        return Err(format!(
            "the output must be a new path: {} already exists; name another output or set `overwrite`",
            output.display()
        ));
    }
    let program = audio_io::read_media(source)?;
    if program.audio.is_empty() {
        return Err(format!(
            "{} carries no decodable audio track",
            source.display()
        ));
    }
    let index = request.track.unwrap_or(0);
    let track = program.audio.get(index).ok_or_else(|| {
        format!(
            "{} carries {} audio tracks, so track {index} does not exist",
            source.display(),
            program.audio.len()
        )
    })?;
    let track = if request.downmix {
        fold_to_stereo(track)
    } else {
        track.clone()
    };

    let (rendered, mut report) =
        apply_with_policy(&track, &request.config, impulse, policy, channel_workers)?;
    report.impulse_response = request
        .impulse_response
        .as_ref()
        .map(|path| path.display().to_string());

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create the output directory: {error}"))?;
        }
    }
    let mut delivery = MediaProgram::audio_only(vec![rendered]);
    if request.strip_metadata {
        delivery.audio[0].name = String::new();
        delivery.audio[0].language = *b"und";
    }
    // The writer refuses to touch a path that already stands there, so a
    // delivery that is asked to replace one is written beside it and moved
    // into place once it is complete.
    let staging = if output.exists() {
        let stem = output
            .file_stem()
            .and_then(|value| value.to_str())
            .unwrap_or("delivery");
        let extension = output
            .extension()
            .and_then(|value| value.to_str())
            .unwrap_or("");
        let mut staging = output.to_path_buf();
        if extension.is_empty() {
            staging.set_file_name(format!(".{stem}.reverb-staging"));
        } else {
            staging.set_file_name(format!(".{stem}.reverb-staging.{extension}"));
        }
        Some(staging)
    } else {
        None
    };
    let destination = staging.as_deref().unwrap_or(output);
    let receipt = audio_io::write_media(
        destination,
        &delivery,
        request.format.as_deref(),
        request.bitrate_kbps,
    )?;
    if let Some(staging) = &staging {
        std::fs::rename(staging, output).map_err(|error| {
            format!(
                "Cannot move the finished delivery into {}: {error}",
                output.display()
            )
        })?;
    }
    let bytes = std::fs::metadata(output).map(|meta| meta.len()).unwrap_or(0);
    let document = json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "bytes": bytes,
        "format": receipt.format.extension(),
        "report": report.to_json(),
    });
    Ok((document, report))
}

/// Reverb every source the request names.
///
/// The effective worker budget is partitioned across files and per-file
/// channels so both multi-file batches and single multichannel files use
/// multiple CPU cores without oversubscription, and results assemble in
/// deterministic source order.
fn run_batch(
    request: &Request,
    impulse: Option<&Soundtrack>,
    policy: &BudgetPolicy,
) -> R<(Vec<(Value, ReverbReport)>, usize)> {
    let total = request.sources.len();
    let total_workers = effective_workers(request.workers, policy);
    let batch_workers = total_workers.clamp(1, total);
    let per_file_workers = (total_workers / batch_workers).max(1);

    if batch_workers <= 1 {
        let mut out = Vec::with_capacity(total);
        for source in &request.sources {
            let output = output_for(source, request)?;
            out.push(process_source(
                source,
                &output,
                request,
                impulse,
                policy,
                per_file_workers,
            )?);
        }
        return Ok((out, total_workers));
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let batches: Vec<Vec<(usize, R<(Value, ReverbReport)>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..batch_workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if index >= total {
                            break;
                        }
                        let source = &request.sources[index];
                        let outcome = output_for(source, request).and_then(|output| {
                            process_source(
                                source,
                                &output,
                                request,
                                impulse,
                                policy,
                                per_file_workers,
                            )
                        });
                        mine.push((index, outcome));
                    }
                    mine
                })
            })
            .collect();
        handles
            .into_iter()
            .map(|handle| handle.join().unwrap_or_default())
            .collect()
    });

    let mut results: Vec<Option<R<(Value, ReverbReport)>>> = vec![None; total];
    for batch in batches {
        for (index, outcome) in batch {
            results[index] = Some(outcome);
        }
    }
    let mut out = Vec::with_capacity(total);
    for (index, result) in results.into_iter().enumerate() {
        match result {
            Some(Ok(value)) => out.push(value),
            Some(Err(error)) => {
                return Err(format!(
                    "{}: {error}",
                    request.sources[index].display()
                ))
            }
            None => return Err("a reverb worker produced no result".to_string()),
        }
    }
    Ok((out, total_workers))
}

/// Run the reverb operation over the sources the request names.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let policy = resolve_resource_policy(request.resource_mode);
    let impulse = match &request.impulse_response {
        Some(path) => Some(read_impulse(path)?),
        None => None,
    };

    if request.action == Action::Monitor {
        let workers = effective_workers(request.workers, &policy);
        let documents = run_monitor(&request, impulse.as_ref(), &policy, workers)?;
        let summary = json!({
            "processed": documents.len(),
            "action": request.action.name(),
            "engine": request.config.engine.name(),
            "room": request.config.room.name(),
            "resource_mode": policy.mode.key(),
            "workers": workers,
            "files": documents,
        });
        if let Some(path) = &request.report {
            write_report(path, &summary)?;
        }
        return Ok(summary);
    }

    let (documents, workers) = run_batch(&request, impulse.as_ref(), &policy)?;

    let summary = json!({
        "processed": documents.len(),
        "action": request.action.name(),
        "engine": request.config.engine.name(),
        "room": request.config.room.name(),
        "resource_mode": policy.mode.key(),
        "workers": workers,
        "files": documents.into_iter().map(|(document, _)| document).collect::<Vec<_>>(),
    });
    if let Some(path) = &request.report {
        write_report(path, &summary)?;
    }
    Ok(summary)
}

/// Play every source the request names through the live room.
///
/// The room streams the programme to the sound card as it is read, so the
/// listener hears the room while the file is still being decoded.
fn run_monitor(
    request: &Request,
    impulse: Option<&Soundtrack>,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<Vec<Value>> {
    let mut documents = Vec::with_capacity(request.sources.len());
    for source in &request.sources {
        documents.push(monitor_source(source, request, impulse, policy, workers)?);
    }
    Ok(documents)
}

/// Stream one source through the live room and out to the sound card.
fn monitor_source(
    source: &Path,
    request: &Request,
    impulse: Option<&Soundtrack>,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<Value> {
    refuse_traversal(source, "source")?;
    let program = audio_io::read_media(source)?;
    if program.audio.is_empty() {
        return Err(format!(
            "{} carries no decodable audio track",
            source.display()
        ));
    }
    let index = request.track.unwrap_or(0);
    let track = program.audio.get(index).ok_or_else(|| {
        format!(
            "{} carries {} audio tracks, so track {index} does not exist",
            source.display(),
            program.audio.len()
        )
    })?;
    let track = if request.downmix {
        fold_to_stereo(track)
    } else {
        track.clone()
    };
    let channels = track.channels.max(1);

    let mut monitor = ReverbMonitor::new_with_policy(
        track.sample_rate,
        channels,
        &request.config,
        impulse,
        request.hardware,
        policy,
        workers,
    )?;
    let frames = track.frames();
    let mut block = vec![0.0f64; MONITOR_CHUNK_FRAMES * channels];
    let mut position = 0usize;
    let mut panel_checked_at = 0u64;
    while position < frames {
        let count = MONITOR_CHUNK_FRAMES.min(frames - position);
        for frame in 0..count {
            for channel in 0..channels {
                let index = frame * channels + channel;
                let source_index = (position + frame) * track.channels + channel;
                block[index] = track.samples.get(source_index).copied().unwrap_or(0.0) as f64;
            }
        }
        monitor.push(&mut block[..count * channels])?;
        position += count;
        // The room is read from the settings panel between blocks, so a room
        // changed while the programme plays takes effect at once.
        let played = position as u64;
        if played.saturating_sub(panel_checked_at) >= u64::from(track.sample_rate) {
            panel_checked_at = played;
            if let Some(room) = panel_room(monitor.config(), &monitor.owned) {
                if room != *monitor.config() {
                    let _ = monitor.apply(&room);
                }
            }
        }
    }
    let report = monitor.finish()?;
    Ok(json!({
        "source": source.display().to_string(),
        "report": report.to_json(),
    }))
}

/// Refuse a saved settings document that names a field the operation does not
/// read, or a value the operation would refuse at run time.
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown audio_reverb field {key:?}"));
        }
        if value.is_null() {
            return Err(format!("The audio_reverb field {key:?} carries null"));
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

    /// A short tone burst, used as the programme under test.
    fn tone(seconds: f64, rate: u32, channels: usize, frequency: f64) -> Soundtrack {
        let frames = (seconds * f64::from(rate)) as usize;
        let mut samples = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let value = (2.0 * PI * frequency * frame as f64 / f64::from(rate)).sin() as f32;
            for _ in 0..channels {
                samples.push(value);
            }
        }
        Soundtrack::new(rate, channels, samples)
    }

    #[test]
    fn the_transform_round_trips_a_signal() {
        let n = 64usize;
        let mut re: Vec<f64> = (0..n).map(|index| (index as f64 * 0.3).sin()).collect();
        let mut im: Vec<f64> = (0..n).map(|index| (index as f64 * 0.11).cos()).collect();
        let original_re = re.clone();
        let original_im = im.clone();
        fft(&mut re, &mut im, false);
        fft(&mut re, &mut im, true);
        for index in 0..n {
            assert!((re[index] - original_re[index]).abs() < 1e-9);
            assert!((im[index] - original_im[index]).abs() < 1e-9);
        }
    }

    #[test]
    fn the_convolution_matches_a_direct_sum() {
        let signal: Vec<f64> = (0..40).map(|index| (index as f64 * 0.2).sin()).collect();
        let impulse: Vec<f64> = (0..5).map(|index| 1.0 / (index + 1) as f64).collect();
        let mut convolution = StreamConvolution::new(&impulse);
        let mut fast = vec![0.0f64; signal.len()];
        convolution.process(&signal, &mut fast);
        let mut tail = vec![0.0f64; impulse.len() - 1];
        let flushed = convolution.flush(&mut tail);
        assert_eq!(flushed, impulse.len() - 1, "the tail is as long as the response");
        fast.extend_from_slice(&tail);
        for index in 0..signal.len() + impulse.len() - 1 {
            let mut expected = 0.0;
            for (tap, value) in impulse.iter().enumerate() {
                if index >= tap && index - tap < signal.len() {
                    expected += signal[index - tap] * value;
                }
            }
            assert!(
                (fast[index] - expected).abs() < 1e-9,
                "sample {index} reads {} against {expected}",
                fast[index]
            );
        }
    }

    #[test]
    fn the_network_decays_at_the_requested_rate() {
        let rate = 48_000u32;
        let config = ReverbConfig {
            damping: 0.0,
            decay_s: 1.0,
            room_size: 0.5,
            ..ReverbConfig::default()
        };
        let programme = tone(0.2, rate, 1, 997.0);
        let (rendered, report) = apply(&programme, &config, None).unwrap();
        assert!(rendered.frames() > programme.frames(), "a tail is added");
        let measured = report.measured_rt60_s.expect("a decay is measured");
        assert!(
            (measured - 1.0).abs() < 0.2,
            "the network decays in {measured} seconds against 1.0"
        );
    }

    #[test]
    fn damping_shortens_the_decay() {
        let rate = 48_000u32;
        let programme = tone(0.2, rate, 1, 997.0);
        let open = ReverbConfig {
            damping: 0.0,
            decay_s: 1.0,
            ..ReverbConfig::default()
        };
        let damped = ReverbConfig {
            damping: 0.9,
            decay_s: 1.0,
            ..ReverbConfig::default()
        };
        let (_, open_report) = apply(&programme, &open, None).unwrap();
        let (_, damped_report) = apply(&programme, &damped, None).unwrap();
        let open = open_report.measured_rt60_s.unwrap();
        let damped = damped_report.measured_rt60_s.unwrap();
        assert!(
            damped < open,
            "the damped room decays in {damped} seconds against {open}"
        );
    }

    #[test]
    fn a_dry_mix_leaves_the_programme_alone() {
        let rate = 48_000u32;
        let programme = tone(0.2, rate, 2, 440.0);
        let config = ReverbConfig {
            mix: 0.0,
            peak_ceiling_db: 0.0,
            ..ReverbConfig::default()
        };
        let (rendered, report) = apply(&programme, &config, None).unwrap();
        assert_eq!(report.ceiling_trim_db, 0.0, "nothing is trimmed");
        let frames = programme.frames();
        for frame in 0..frames {
            for channel in 0..2 {
                let source = programme.samples[frame * 2 + channel];
                let rendered = rendered.samples[frame * 2 + channel];
                assert!((source - rendered).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn the_ceiling_holds_the_sum_inside_the_range() {
        let rate = 48_000u32;
        let programme = tone(0.2, rate, 2, 440.0);
        let config = ReverbConfig {
            mix: 1.0,
            reverb_gain_db: 24.0,
            peak_ceiling_db: -6.0,
            ..ReverbConfig::default()
        };
        let (rendered, report) = apply(&programme, &config, None).unwrap();
        let ceiling = 10f64.powf(-6.0 / 20.0);
        let loudest = rendered
            .samples
            .iter()
            .fold(0.0f32, |peak, value| peak.max(value.abs()));
        assert!(
            f64::from(loudest) <= ceiling + 1e-6,
            "the output reaches {loudest} against a ceiling of {ceiling}"
        );
        assert!(report.ceiling_trim_db < 0.0, "the trim is reported");
    }

    #[test]
    fn the_convolution_engine_reverb_the_programme() {
        let rate = 48_000u32;
        let programme = tone(0.1, rate, 1, 997.0);
        let mut impulse = Soundtrack::new(rate, 1, vec![0.0]);
        impulse.samples = vec![1.0; 200];
        let config = ReverbConfig {
            engine: Engine::Convolution,
            mix: 1.0,
            predelay_ms: 0.0,
            ..ReverbConfig::default()
        };
        let (rendered, report) = apply(&programme, &config, Some(&impulse)).unwrap();
        assert_eq!(rendered.frames(), programme.frames() + 199);
        assert!(report.tail_frames >= 199);
        assert!(report.wet_peak_dbfs > -120.0);
    }

    #[test]
    fn the_pre_delay_holds_the_reverb_back() {
        let rate = 48_000u32;
        let programme = tone(0.1, rate, 1, 997.0);
        let held = ReverbConfig {
            predelay_ms: 50.0,
            mix: 1.0,
            ..ReverbConfig::default()
        };
        let (rendered, report) = apply(&programme, &held, None).unwrap();
        let delay = (50.0 / 1000.0 * f64::from(rate)) as usize;
        assert!(report.tail_frames >= delay);
        // The wet signal has not reached the listener yet, so the first
        // samples of the delivery carry nothing.
        let quiet = rendered.samples[..delay]
            .iter()
            .all(|value| value.abs() < 1e-6);
        assert!(quiet, "the reverb waits out the pre-delay");
    }

    #[test]
    fn a_request_without_a_source_is_refused() {
        let error = operation(&json!({})).unwrap_err();
        assert!(error.contains("no source"), "the error reads {error}");
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let error = operation(&json!({"source": "a.wav", "colour": "blue"})).unwrap_err();
        assert!(error.contains("colour"), "the error reads {error}");
    }

    #[test]
    fn the_convolution_engine_needs_an_impulse_response() {
        let error = operation(&json!({"source": "a.wav", "engine": "convolution"})).unwrap_err();
        assert!(
            error.contains("impulse response"),
            "the error reads {error}"
        );
    }

    #[test]
    fn an_out_of_range_number_is_refused() {
        let error = operation(&json!({"source": "a.wav", "mix": 4.0})).unwrap_err();
        assert!(error.contains("mix"), "the error reads {error}");
    }

    #[test]
    fn the_saved_defaults_accept_the_published_fields() {
        let mut values = Map::new();
        values.insert("room".into(), json!("hall"));
        values.insert("mix".into(), json!(0.3));
        values.insert("decay_s".into(), json!(1.5));
        validate_defaults(&values).expect("the published fields pass");
        let mut bad = Map::new();
        bad.insert("colour".into(), json!("blue"));
        assert!(validate_defaults(&bad).is_err());
        let mut null = Map::new();
        null.insert("mix".into(), Value::Null);
        assert!(validate_defaults(&null).is_err());
    }

    /// Every field the operations widget declares for this operation is
    /// accepted by the request table, so a GUI or MCP client can never
    /// declare a field the engine then refuses.
    #[test]
    fn the_widget_declaration_agrees_with_the_request_table() {
        let document: Value = serde_json::from_str(include_str!(
            "../design/widgets/widget.disc-library.operations.dzv3"
        ))
        .expect("the operations widget declaration parses");
        let control = document["controls"]["audio_reverb"]
            .as_object()
            .expect("the operation carries a .dzv3 control");
        let specs = control["fields"]
            .as_array()
            .expect("the operation declares fields");
        assert!(!specs.is_empty(), "the operation declares fields");
        let entry = crate::operation_contract::tool(
            "audio_reverb",
            "Room acoustics and reverb",
            "{}",
        );
        let fields = entry["inputSchema"]["properties"]
            .as_object()
            .expect("the request table publishes properties");
        for spec in specs.iter().filter_map(Value::as_str) {
            let key = spec.split(':').next().unwrap_or(spec);
            assert!(
                fields.contains_key(key),
                "the widget declares {key} but the request table rejects it"
            );
        }
        for key in FIELDS {
            assert!(
                fields.contains_key(*key),
                "the request table rejects {key}"
            );
        }
    }

    #[test]
    fn the_diffusion_thins_the_reflections() {
        assert_eq!(diffusion_taps(0.0), MIN_EARLY_TAPS);
        assert_eq!(diffusion_taps(1.0), MAX_EARLY_TAPS);
        assert_eq!(diffusion_stages(0.0), MIN_DIFFUSION_STAGES);
        assert_eq!(diffusion_stages(1.0), MAX_DIFFUSION_STAGES);
        assert!(
            diffusion_taps(0.2) < diffusion_taps(0.8),
            "the diffusion thins the reflections"
        );
        assert!(
            diffusion_stages(0.2) <= diffusion_stages(0.8),
            "the diffusion thins the late decay"
        );
    }

    #[test]
    fn a_diffuse_room_answers_with_more_reflections() {
        let rate = 48_000u32;
        let mut samples = vec![0.0f32; 4 * rate as usize];
        samples[0] = 1.0;
        let programme = Soundtrack::new(rate, 1, samples);
        // The room's own answer to an impulse: a thin room gives back a few
        // distinct echoes, a diffuse room gives back a dense cluster.
        let answer = |diffusion: f64| -> f64 {
            let config = ReverbConfig {
                mix: 1.0,
                diffusion,
                ..ReverbConfig::default()
            };
            let (rendered, _) = apply(&programme, &config, None).unwrap();
            let window = &rendered.samples[..(0.3 * f64::from(rate)) as usize];
            let energy: f64 = window
                .iter()
                .map(|value| f64::from(*value) * f64::from(*value))
                .sum();
            (energy / window.len() as f64).sqrt()
        };
        let thin = answer(0.0);
        let middle = answer(0.5);
        let dense = answer(1.0);
        assert!(
            thin < middle && middle < dense,
            "a diffuse room answers with more reflections: {thin}, {middle}, {dense}"
        );
    }

    #[test]
    fn the_streaming_chain_reads_a_whole_file_in_blocks() {
        let rate = 48_000u32;
        let config = ReverbConfig {
            mix: 0.4,
            decay_s: 1.2,
            diffusion: 0.6,
            ..ReverbConfig::default()
        };
        let programme = tone(0.25, rate, 2, 440.0);
        let (rendered, report) = apply(&programme, &config, None).unwrap();
        let fed = report.output_frames;

        // The same programme through the chain, block after block.
        let mut chain = ReverbChain::new(rate, 2, &config, None).unwrap();
        let mut produced = Vec::with_capacity(fed * 2);
        let mut position = 0usize;
        while position < fed {
            let count = 512.min(fed - position);
            let mut block = vec![0.0f64; count * 2];
            for frame in 0..count {
                for channel in 0..2 {
                    let source = (position + frame) * 2 + channel;
                    if source < programme.samples.len() {
                        block[frame * 2 + channel] = f64::from(programme.samples[source]);
                    }
                }
            }
            chain.process(&mut block).unwrap();
            produced.extend_from_slice(&block);
            position += count;
        }
        assert_eq!(
            produced.len(),
            rendered.samples.len(),
            "the chain and the file path deliver the same frames"
        );
        // The file path holds the sum inside the ceiling, so the delivery is
        // the chain's signal trimmed.
        let trim = 10f64.powf(report.ceiling_trim_db / 20.0);
        for index in 0..produced.len() {
            assert!(
                (produced[index] * trim - f64::from(rendered.samples[index])).abs() < 1e-6,
                "sample {index} reads {} against {}",
                produced[index] * trim,
                rendered.samples[index]
            );
        }
    }

    #[test]
    fn the_room_is_reconfigured_while_it_rings() {
        let rate = 48_000u32;
        let config = ReverbConfig {
            mix: 0.5,
            decay_s: 2.0,
            ..ReverbConfig::default()
        };
        // A burst, then silence: the level that is left tells how long the
        // room rings for.
        let ring = |chain: &mut ReverbChain| -> f64 {
            let mut block = vec![0.0f64; 4_096];
            for (index, value) in block.iter_mut().enumerate() {
                *value = (2.0 * PI * 440.0 * index as f64 / f64::from(rate)).sin();
            }
            chain.process(&mut block).unwrap();
            let mut silence = vec![0.0f64; 16_384];
            chain.process(&mut silence).unwrap();
            silence[8_192..]
                .iter()
                .fold(0.0f64, |peak, value| peak.max(value.abs()))
        };

        let mut long_chain = ReverbChain::new(rate, 1, &config, None).unwrap();
        let long_ring = ring(&mut long_chain);
        assert!(long_ring > 1e-4, "the room rings on");

        // The decay is changed between blocks; the tail keeps ringing.
        let mut chain = ReverbChain::new(rate, 1, &config, None).unwrap();
        ring(&mut chain);
        let mut shorter = config.clone();
        shorter.decay_s = 0.3;
        chain.apply(&shorter).unwrap();
        assert_eq!(chain.config().decay_s, 0.3, "the room takes the new decay");
        let mut tail = vec![0.0f64; 16_384];
        chain.process(&mut tail).unwrap();
        let short_ring = tail[8_192..]
            .iter()
            .fold(0.0f64, |peak, value| peak.max(value.abs()));
        assert!(short_ring > 0.0, "the tail is still ringing after the change");
        assert!(
            short_ring < long_ring,
            "the shorter decay rings down faster: {short_ring} against {long_ring}"
        );

        // The mix is changed too, and the room keeps its tail.
        let mut drier = shorter.clone();
        drier.mix = 0.05;
        chain.apply(&drier).unwrap();
        assert_eq!(chain.config().mix, 0.05, "the room takes the new mix");
        assert_eq!(
            chain.frames_in(),
            36_864,
            "the chain counts the frames it has read"
        );
    }

    #[test]
    fn the_live_room_streams_to_the_sink() {
        let rate = 48_000u32;
        let config = ReverbConfig {
            mix: 0.5,
            ..ReverbConfig::default()
        };
        let mut monitor = ReverbMonitor::new(rate, 1, &config, None, false).unwrap();
        let mut block = vec![0.0f64; 1_024];
        for (index, value) in block.iter_mut().enumerate() {
            *value = (2.0 * PI * 220.0 * index as f64 / f64::from(rate)).sin();
        }
        monitor.push(&mut block).unwrap();
        let report = monitor.finish().unwrap();
        assert_eq!(report.frames_in, 1_024, "the room read the block");
        assert!(!report.backend.is_empty(), "the receipt names the backend");
        assert!(
            report.samples_written >= 1_024,
            "the sink took the block: {}",
            report.samples_written
        );
        assert!(report.duration_seconds > 0.0, "the room measured the time");
    }

    #[test]
    fn the_convolution_engine_resamples_impulse_responses_to_programme_rate() {
        let prog_rate = 48_000u32;
        // Build a 24 kHz impulse response with a single unit spike at t = 0.01 s
        // (frame 240 at 24 kHz -> frame 480 at 48 kHz) and duration 0.05 s.
        let low_rate = 24_000u32;
        let low_frames = (0.05 * f64::from(low_rate)) as usize; // 1,200 frames
        let mut low_samples = vec![0.0f32; low_frames];
        low_samples[240] = 1.0;
        let low_ir = Soundtrack::new(low_rate, 1, low_samples);

        // Programme: single unit impulse at frame 0 at 48 kHz.
        let mut prog_samples = vec![0.0f32; 2_400];
        prog_samples[0] = 1.0;
        let programme = Soundtrack::new(prog_rate, 1, prog_samples);
        let config = ReverbConfig {
            engine: Engine::Convolution,
            mix: 1.0,
            predelay_ms: 0.0,
            low_cut_hz: 0.0,
            peak_ceiling_db: 0.0,
            ..ReverbConfig::default()
        };
        let (rendered_up, report_up) = apply(&programme, &config, Some(&low_ir)).unwrap();
        let expected_ir_frames = 2_400usize; // 0.05 s at 48 kHz
        assert_eq!(
            rendered_up.frames(),
            programme.frames() + expected_ir_frames - 1,
            "24 kHz IR must be resampled to 48 kHz length"
        );
        assert_eq!(report_up.tail_frames, expected_ir_frames - 1);
        let peak_idx_up = rendered_up
            .samples
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            peak_idx_up, 480,
            "impulse at 10 ms (240 @ 24 kHz) must land at frame 480 @ 48 kHz, got {peak_idx_up}"
        );

        // Downsampling case: 96 kHz IR with spike at 0.01 s (frame 960 -> frame 480 @ 48 kHz).
        let high_rate = 96_000u32;
        let high_frames = (0.05 * f64::from(high_rate)) as usize; // 4,800 frames
        let mut high_samples = vec![0.0f32; high_frames];
        high_samples[960] = 1.0;
        let high_ir = Soundtrack::new(high_rate, 1, high_samples);
        let (rendered_dn, _) = apply(&programme, &config, Some(&high_ir)).unwrap();
        assert_eq!(rendered_dn.frames(), programme.frames() + expected_ir_frames - 1);
        let peak_idx_dn = rendered_dn
            .samples
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.abs().partial_cmp(&b.1.abs()).unwrap())
            .map(|(i, _)| i)
            .unwrap();
        assert_eq!(
            peak_idx_dn, 480,
            "impulse at 10 ms (960 @ 96 kHz) must land at frame 480 @ 48 kHz, got {peak_idx_dn}"
        );

        // Pitch preservation: a 1,000 Hz resonant IR sampled at 24 kHz must still
        // resonate at 1,000 Hz (not 2,000 Hz) after resampling to 48 kHz.
        let res_frames = (0.1 * f64::from(low_rate)) as usize;
        let res_samples: Vec<f32> = (0..res_frames)
            .map(|i| {
                let t = i as f64 / f64::from(low_rate);
                ((2.0 * PI * 1_000.0 * t).cos() * (-t / 0.05).exp()) as f32
            })
            .collect();
        let res_ir = Soundtrack::new(low_rate, 1, res_samples);
        let resampled = impulse_response_channels(&res_ir, prog_rate).unwrap();
        let ch = &resampled[0];
        let dft_mag = |freq_hz: f64| -> f64 {
            let mut re = 0.0f64;
            let mut im = 0.0f64;
            for (i, &s) in ch.iter().enumerate() {
                let angle = 2.0 * PI * freq_hz * (i as f64) / f64::from(prog_rate);
                re += s * angle.cos();
                im -= s * angle.sin();
            }
            (re * re + im * im).sqrt()
        };
        let mag_1k = dft_mag(1_000.0);
        let mag_2k = dft_mag(2_000.0);
        assert!(
            mag_1k > mag_2k * 5.0,
            "resampled IR must preserve 1 kHz resonance (1k={mag_1k}, 2k={mag_2k})"
        );
    }

    #[test]
    fn partitioned_convolution_matches_direct_sum_across_chunk_sizes() {
        let signal: Vec<f64> = (0..600).map(|i| (i as f64 * 0.13).sin() * 0.5).collect();
        // Multi-partition impulse (> STREAM_CHUNK_FRAMES) is expensive for O(N*M)
        // direct sum, so test a 5,000-sample sparse impulse where direct sum is O(N*K).
        let mut impulse = vec![0.0f64; 5_000];
        let taps = [(0usize, 0.8), (17, -0.4), (4_095, 0.35), (4_096, -0.25), (4_999, 0.5)];
        for &(pos, gain) in &taps {
            impulse[pos] = gain;
        }
        let mut conv = StreamConvolution::new(&impulse);
        let mut got = Vec::with_capacity(signal.len() + impulse.len() - 1);
        let mut offset = 0usize;
        for chunk_len in [37usize, 128, 300, 135] {
            let take = chunk_len.min(signal.len() - offset);
            let mut out = vec![0.0f64; take];
            conv.process(&signal[offset..offset + take], &mut out);
            got.extend_from_slice(&out);
            offset += take;
        }
        assert_eq!(offset, signal.len());
        let mut remaining = impulse.len() - 1;
        while remaining > 0 {
            let want = 1_000.min(remaining);
            let mut tail = vec![0.0f64; want];
            let flushed = conv.flush(&mut tail);
            assert_eq!(flushed, want);
            got.extend_from_slice(&tail[..flushed]);
            remaining -= flushed;
        }
        assert_eq!(got.len(), signal.len() + impulse.len() - 1);
        for (index, &actual) in got.iter().enumerate() {
            let mut expected = 0.0;
            for &(pos, gain) in &taps {
                if index >= pos && index - pos < signal.len() {
                    expected += signal[index - pos] * gain;
                }
            }
            assert!(
                (actual - expected).abs() < 1e-9,
                "partitioned sample {index}: got {actual}, expected {expected}"
            );
        }
    }

    #[test]
    fn impulse_response_longer_than_ten_seconds_is_accepted() {
        let rate = 48_000u32;
        let ir_frames = 12 * rate as usize; // 12 seconds (> previous 10s cap)
        let mut ir_samples = vec![0.0f32; ir_frames];
        ir_samples[0] = 0.5;
        ir_samples[11 * rate as usize] = 0.5; // echo at 11.0 seconds
        let impulse = Soundtrack::new(rate, 1, ir_samples);

        let mut prog_samples = vec![0.0f32; 4_096];
        prog_samples[0] = 0.8;
        let programme = Soundtrack::new(rate, 1, prog_samples);
        let config = ReverbConfig {
            engine: Engine::Convolution,
            mix: 1.0,
            predelay_ms: 0.0,
            low_cut_hz: 0.0,
            peak_ceiling_db: 0.0,
            ..ReverbConfig::default()
        };
        let (rendered, report) = apply(&programme, &config, Some(&impulse)).unwrap();
        assert_eq!(rendered.frames(), programme.frames() + ir_frames - 1);
        assert!(report.tail_seconds > 11.9);
        assert!(
            (rendered.samples[11 * rate as usize] - 0.4).abs() < 1e-4,
            "11-second echo must be preserved, got {}",
            rendered.samples[11 * rate as usize]
        );
    }

    #[test]
    fn workers_above_256_are_accepted_without_cap() {
        let req = request_of(&json!({
            "source": "programme.wav",
            "output": "out.wav",
            "workers": 512,
        }))
        .expect("workers > 256 must not be artificially capped");
        assert_eq!(req.workers, 512);
    }

    #[test]
    fn multichannel_programmes_are_reverberated_without_forced_downmix() {
        let rate = 48_000u32;
        let channels = 6usize;
        let frames = (0.2 * f64::from(rate)) as usize;
        let mut samples = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let t = frame as f64 / f64::from(rate);
            for ch in 0..channels {
                let hz = 220.0 * (ch + 1) as f64;
                samples.push(((2.0 * PI * hz * t).sin() * 0.25) as f32);
            }
        }
        let programme = Soundtrack::new(rate, channels, samples);
        let config = ReverbConfig {
            mix: 0.6,
            decay_s: 0.6,
            ..ReverbConfig::default()
        };
        let (rendered, report) = apply(&programme, &config, None).unwrap();
        assert_eq!(rendered.channels, channels);
        assert_eq!(report.channels, channels);
        assert!(rendered.frames() > programme.frames());
        // Every channel carries non-zero reverb tail past the dry programme.
        for ch in 0..channels {
            let tail_peak = (frames..rendered.frames())
                .map(|f| rendered.samples[f * channels + ch].abs())
                .fold(0.0f32, f32::max);
            assert!(tail_peak > 1e-4, "channel {ch} must carry reverb tail");
        }

        // Multichannel convolution with a stereo IR also succeeds and preserves 6 channels.
        let mut ir = vec![0.0f32; 512 * 2];
        ir[0] = 0.7;
        ir[1] = 0.6;
        ir[200 * 2] = 0.3;
        ir[240 * 2 + 1] = 0.25;
        let impulse = Soundtrack::new(rate, 2, ir);
        let conv_cfg = ReverbConfig {
            engine: Engine::Convolution,
            mix: 1.0,
            predelay_ms: 0.0,
            ..ReverbConfig::default()
        };
        let (conv_out, conv_report) = apply(&programme, &conv_cfg, Some(&impulse)).unwrap();
        assert_eq!(conv_out.channels, channels);
        assert_eq!(conv_report.channels, channels);

        // Live monitor accepts multichannel audio without forced downmix.
        let mut monitor = ReverbMonitor::new(rate, channels, &config, None, false).unwrap();
        let mut block = vec![0.1f64; 512 * channels];
        monitor.push(&mut block).unwrap();
        let mon_report = monitor.finish().unwrap();
        assert_eq!(mon_report.channels, channels);
    }

    #[test]
    fn offline_apply_enforces_memory_budget_and_per_request_override_without_mutating_global_state() {
        let rate = 48_000u32;
        let programme = tone(0.5, rate, 2, 440.0);
        let config = ReverbConfig {
            decay_s: 0.8,
            ..ReverbConfig::default()
        };

        // Snapshot global memory_budget state before any per-request policy resolution.
        let before = crate::memory_budget::shared_config();
        let cap = crate::memory_budget::measure_system();

        // Under a tight Standard ceiling, offline apply refuses before allocating.
        let tight_standard = crate::memory_budget::BudgetPolicy::with_ceiling(
            ResourceMode::Standard,
            cap,
            0,
            crate::memory_budget::Ceiling::Bytes(64 * 1024),
        );
        let std_err = apply_with_policy(&programme, &config, None, &tight_standard, 2).unwrap_err();
        assert!(
            std_err.contains("memory") && std_err.contains("standard"),
            "tight Standard ceiling must refuse offline apply: {std_err}"
        );

        // A per-request YOLO policy lifts the exact same tight ceiling and succeeds.
        let yolo_over_tight = crate::memory_budget::BudgetPolicy::with_ceiling(
            ResourceMode::Yolo,
            cap,
            0,
            crate::memory_budget::Ceiling::Bytes(64 * 1024),
        );
        let (_, yolo_report) =
            apply_with_policy(&programme, &config, None, &yolo_over_tight, 2)
                .expect("per-request YOLO override lifts software ceiling");
        assert_eq!(yolo_report.resource_mode, "yolo");
        assert!(yolo_report.memory_budget_bytes > 64 * 1024);

        // Resolving per-request modes (yolo, performance, standard) never mutates global state.
        let resolved_yolo = resolve_resource_policy(Some(ResourceMode::Yolo));
        assert_eq!(resolved_yolo.mode, ResourceMode::Yolo);
        let resolved_perf = resolve_resource_policy(Some(ResourceMode::Performance));
        assert_eq!(resolved_perf.mode, ResourceMode::Performance);
        let resolved_std = resolve_resource_policy(Some(ResourceMode::Standard));
        assert_eq!(resolved_std.mode, ResourceMode::Standard);
        assert_eq!(
            crate::memory_budget::shared_config(),
            before,
            "per-request resource_mode resolution must never mutate global memory_budget state"
        );

        // Live monitor also enforces a tight Standard ceiling and lifts it in YOLO.
        let mon_err = ReverbMonitor::new_with_policy(
            rate,
            2,
            &config,
            None,
            false,
            &tight_standard,
            2,
        )
        .err()
        .expect("tight Standard ceiling must refuse live monitor");
        assert!(mon_err.contains("standard"), "{mon_err}");
        let mut mon_yolo =
            ReverbMonitor::new_with_policy(rate, 2, &config, None, false, &yolo_over_tight, 2)
                .expect("YOLO live monitor lifts tight ceiling");
        assert_eq!(mon_yolo.finish().unwrap().resource_mode, "yolo");
    }

    #[test]
    fn single_file_parallel_channel_processing_is_bit_exact_with_serial() {
        let rate = 48_000u32;
        let channels = 6usize;
        let frames = 12_000usize;
        let mut samples = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let t = frame as f64 / f64::from(rate);
            for ch in 0..channels {
                samples.push(((2.0 * PI * (300.0 + 75.0 * ch as f64) * t).sin() * 0.2) as f32);
            }
        }
        let programme = Soundtrack::new(rate, channels, samples);
        let policy = crate::memory_budget::system_policy_for(ResourceMode::Yolo);

        // Algorithmic engine: workers=1 vs workers=4
        let alg_cfg = ReverbConfig {
            decay_s: 0.7,
            mix: 0.5,
            stereo_width: 0.8,
            ..ReverbConfig::default()
        };
        let (serial_alg, serial_alg_rep) =
            apply_with_policy(&programme, &alg_cfg, None, &policy, 1).unwrap();
        let (par_alg, par_alg_rep) =
            apply_with_policy(&programme, &alg_cfg, None, &policy, 4).unwrap();
        assert_eq!(serial_alg_rep.channel_workers, 1);
        assert_eq!(par_alg_rep.channel_workers, 4);
        assert_eq!(serial_alg.samples, par_alg.samples);
        assert_eq!(serial_alg_rep.measured_rt60_s, par_alg_rep.measured_rt60_s);

        // Convolution engine: workers=1 vs workers=4
        let mut ir = vec![0.0f32; 6_000 * 2];
        ir[0] = 0.6;
        ir[1] = 0.5;
        ir[4_500 * 2] = 0.25;
        ir[4_800 * 2 + 1] = 0.2;
        let impulse = Soundtrack::new(rate, 2, ir);
        let conv_cfg = ReverbConfig {
            engine: Engine::Convolution,
            mix: 0.7,
            predelay_ms: 5.0,
            ..ReverbConfig::default()
        };
        let (serial_conv, _) =
            apply_with_policy(&programme, &conv_cfg, Some(&impulse), &policy, 1).unwrap();
        let (par_conv, par_conv_rep) =
            apply_with_policy(&programme, &conv_cfg, Some(&impulse), &policy, 4).unwrap();
        assert_eq!(par_conv_rep.channel_workers, 4);
        assert_eq!(serial_conv.samples, par_conv.samples);

        // Streaming ReverbChain::process and flush: workers=1 vs workers=4
        let mut chain1 = ReverbChain::new_with_workers(rate, channels, &conv_cfg, Some(&impulse), 1).unwrap();
        let mut chain4 = ReverbChain::new_with_workers(rate, channels, &conv_cfg, Some(&impulse), 4).unwrap();
        let mut blk1: Vec<f64> = programme.samples.iter().map(|&s| f64::from(s)).collect();
        let mut blk4 = blk1.clone();
        chain1.process(&mut blk1).unwrap();
        chain4.process(&mut blk4).unwrap();
        assert_eq!(blk1, blk4);
        let mut tail1 = vec![0.0f64; chain1.tail_frames() * channels];
        let mut tail4 = vec![0.0f64; chain4.tail_frames() * channels];
        assert_eq!(chain1.flush(&mut tail1), chain4.flush(&mut tail4));
        assert_eq!(tail1, tail4);
    }
}
