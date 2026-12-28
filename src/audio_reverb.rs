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
use disc_library::audio_codecs::AudioFormat;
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

/// The longest impulse response the convolution engine accepts, in seconds.
const MAX_IMPULSE_SECONDS: f64 = 10.0;

/// The window the reverberation-time measurement reads its envelope over, in
/// seconds.
const MEASURE_WINDOW_SECONDS: f64 = 0.02;

/// The fall the reverberation-time measurement looks for, in decibels.
const MEASURE_FALL_DB: f64 = 60.0;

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

// ---------------------------------------------------------------------------
// The fields the operation reads
// ---------------------------------------------------------------------------

/// Every field the operation reads.
pub const FIELDS: &[&str] = &[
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
    "workers",
];

/// The fields a saved settings document may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "engine",
    "room",
    "room_size",
    "decay_s",
    "damping",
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
    "workers",
    "name_template",
];

// ---------------------------------------------------------------------------
// The configuration and the report
// ---------------------------------------------------------------------------

/// The complete acoustics a request resolves to.
#[derive(Debug, Clone)]
pub struct ReverbConfig {
    pub engine: Engine,
    pub room: Room,
    pub room_size: f64,
    pub decay_s: f64,
    pub damping: f64,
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
        })
    }
}

/// The full request, read and checked.
#[derive(Debug, Clone)]
struct Request {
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
    workers: usize,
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
}

impl Channel {
    /// The network over one sample, returning the reverberated signal.
    fn process(&mut self, input: f64) -> f64 {
        let mut sum = 0.0;
        for comb in &mut self.combs {
            sum += comb.process(input);
        }
        for allpass in &mut self.allpasses {
            sum = allpass.process(sum);
        }
        sum
    }
}

/// Build the filters of one channel of the network.
///
/// The comb feedback is solved from the requested reverberation time: a comb
/// that delays by `d` seconds and repeats at `g` loses sixty decibels after
/// `-3 * log10(g) / d` seconds, so `g` is `10^(-3 * d / rt60)`. Every comb
/// then shares the same decay rate, which is what makes the network decay at
/// the rate the request asks for.
fn build_channel(rate: u32, config: &ReverbConfig, right: bool) -> Channel {
    let rate_scale = f64::from(rate) / 44_100.0;
    let size_scale = 0.7 + 0.5 * config.room_size;
    let spread = (STEREO_SPREAD as f64 * rate_scale).round() as usize;
    let mut combs = Vec::with_capacity(COMB_DELAYS.len());
    for base in COMB_DELAYS {
        let mut delay = ((base as f64) * size_scale * rate_scale).round() as usize;
        if right {
            delay += spread;
        }
        let delay = delay.max(8);
        let seconds = delay as f64 / f64::from(rate);
        let feedback = (10f64.powf(-3.0 * seconds / config.decay_s)).clamp(0.0, 0.995);
        combs.push(Comb::new(delay, feedback, config.damping));
    }
    let mut allpasses = Vec::with_capacity(ALLPASS_DELAYS.len());
    for base in ALLPASS_DELAYS {
        let mut delay = ((base as f64) * size_scale * rate_scale).round() as usize;
        if right {
            delay += spread;
        }
        allpasses.push(Allpass::new(delay.max(8)));
    }
    Channel { combs, allpasses }
}

/// The early reflections of one channel, as tap delays in samples and gains.
fn build_early_reflections(rate: u32, config: &ReverbConfig, right: bool) -> Vec<(usize, f64)> {
    let size_scale = 0.6 + 0.8 * config.room_size;
    let stretch = if right { 1.06 } else { 1.0 };
    let trim = if right { 0.90 } else { 1.0 };
    EARLY_DELAYS_MS
        .iter()
        .zip(EARLY_GAINS.iter())
        .map(|(&milliseconds, &gain)| {
            let delay = (((milliseconds * size_scale * stretch) / 1000.0) * f64::from(rate)).round();
            (delay.max(1.0) as usize, gain * trim)
        })
        .collect()
}

/// The early reflections over one channel of the programme.
fn early_reflections(signal: &[f64], taps: &[(usize, f64)]) -> Vec<f64> {
    let mut out = signal.to_vec();
    for (delay, gain) in taps {
        for (index, value) in signal.iter().enumerate() {
            if index >= *delay {
                out[index] += value * gain;
            }
        }
    }
    out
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

/// Convolve a signal with an impulse response, through an overlap-add layout.
///
/// The transform size is the next power of two above twice the response, so
/// one block of the signal can be convolved with the whole response without
/// the block wrapping around inside the transform.
fn convolve(signal: &[f64], impulse: &[f64]) -> Vec<f64> {
    let m = impulse.len();
    let n = signal.len();
    if m == 0 || n == 0 {
        return Vec::new();
    }
    let out_len = n + m - 1;
    let mut size = 1usize;
    while size < m * 2 {
        size <<= 1;
    }
    let block = size - m + 1;

    let mut impulse_re = vec![0.0f64; size];
    let mut impulse_im = vec![0.0f64; size];
    impulse_re[..m].copy_from_slice(impulse);
    fft(&mut impulse_re, &mut impulse_im, false);

    let mut out = vec![0.0f64; out_len];
    let mut block_re = vec![0.0f64; size];
    let mut block_im = vec![0.0f64; size];
    let mut position = 0usize;
    while position < n {
        let count = block.min(n - position);
        for index in 0..size {
            block_re[index] = 0.0;
            block_im[index] = 0.0;
        }
        block_re[..count].copy_from_slice(&signal[position..position + count]);
        fft(&mut block_re, &mut block_im, false);
        for index in 0..size {
            let (a_re, a_im) = (block_re[index], block_im[index]);
            let (b_re, b_im) = (impulse_re[index], impulse_im[index]);
            block_re[index] = a_re * b_re - a_im * b_im;
            block_im[index] = a_re * b_im + a_im * b_re;
        }
        fft(&mut block_re, &mut block_im, true);
        for index in 0..count + m - 1 {
            out[position + index] += block_re[index];
        }
        position += block;
    }
    out
}

// ---------------------------------------------------------------------------
// The filters that shape the wet signal
// ---------------------------------------------------------------------------

/// A one-pole high-pass, applied in place.
fn high_pass(signal: &mut [f64], rate: u32, cutoff_hz: f64) {
    if cutoff_hz <= 0.0 || signal.is_empty() {
        return;
    }
    let nyquist = f64::from(rate) / 2.0;
    if cutoff_hz >= nyquist {
        return;
    }
    let dt = 1.0 / f64::from(rate);
    let rc = 1.0 / (2.0 * PI * cutoff_hz);
    let alpha = rc / (rc + dt);
    let mut previous_input = 0.0f64;
    let mut previous_output = 0.0f64;
    for value in signal.iter_mut() {
        let input = *value;
        let output = alpha * (previous_output + input - previous_input);
        previous_input = input;
        previous_output = output;
        *value = output;
    }
}

/// Hold a signal back by a delay, growing it by the delay so the decay that
/// follows the programme is not lost off the end.
fn pre_delay(signal: &[f64], delay: usize) -> Vec<f64> {
    if delay == 0 {
        return signal.to_vec();
    }
    let mut out = vec![0.0f64; delay];
    out.extend_from_slice(signal);
    out
}

/// Narrow or widen the stereo image of a wet pair.
fn stereo_width(wet: &mut [Vec<f64>], width: f64) {
    if wet.len() < 2 {
        return;
    }
    let width = width.clamp(0.0, 1.0);
    let frames = wet[0].len().min(wet[1].len());
    for index in 0..frames {
        let left = wet[0][index];
        let right = wet[1][index];
        let mid = 0.5 * (left + right);
        let side = 0.5 * (left - right);
        wet[0][index] = mid + width * side;
        wet[1][index] = mid - width * side;
    }
}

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

/// The reverberation time of a wet signal, measured from its envelope.
///
/// The envelope is read over short windows. The measurement takes the loudest
/// window as the reference and finds the moment the envelope has fallen the
/// requested number of decibels below it.
fn measure_rt60(wet: &[Vec<f64>], rate: u32) -> Option<f64> {
    let frames = wet.iter().map(|channel| channel.len()).min()?;
    let window = ((MEASURE_WINDOW_SECONDS * f64::from(rate)).round() as usize).max(1);
    if frames < window * 4 {
        return None;
    }
    let windows = frames / window;
    let mut envelope = Vec::with_capacity(windows);
    for index in 0..windows {
        let mut sum = 0.0f64;
        let mut count = 0usize;
        for channel in wet {
            for sample in &channel[index * window..(index + 1) * window] {
                sum += sample * sample;
                count += 1;
            }
        }
        envelope.push((sum / count.max(1) as f64).sqrt());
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

// ---------------------------------------------------------------------------
// The engines
// ---------------------------------------------------------------------------

/// The wet signal of the algorithmic engine, and the tail it added.
fn algorithmic_wet(
    dry: &[Vec<f64>],
    rate: u32,
    config: &ReverbConfig,
) -> R<(Vec<Vec<f64>>, usize)> {
    let channels = dry.len().max(1);
    let frames = dry[0].len();
    let tail = ((config.decay_s * 1.3 + 0.1) * f64::from(rate)).round() as usize;
    let total = frames + tail;

    let mut wet: Vec<Vec<f64>> = Vec::with_capacity(channels);
    for channel in 0..channels {
        let right = channels > 1 && channel == 1;
        let mut network = build_channel(rate, config, right);
        let taps = build_early_reflections(rate, config, right);
        let mut input = vec![0.0f64; total];
        input[..frames].copy_from_slice(&dry[channel]);
        let input = if config.early_reflections {
            early_reflections(&input, &taps)
        } else {
            input
        };
        let mut output = Vec::with_capacity(total);
        for value in input {
            output.push(network.process(value));
        }
        wet.push(output);
    }
    Ok((wet, tail))
}

/// The wet signal of the convolution engine, and the tail it added.
fn convolution_wet(
    dry: &[Vec<f64>],
    rate: u32,
    config: &ReverbConfig,
    impulse: &Soundtrack,
) -> R<(Vec<Vec<f64>>, usize)> {
    let impulse_channels = impulse.channels.max(1);
    let impulse_frames = impulse.frames();
    if impulse_frames == 0 {
        return Err("The impulse response carries no frames".to_string());
    }
    let longest = (MAX_IMPULSE_SECONDS * f64::from(rate)).round() as usize;
    if impulse_frames > longest {
        return Err(format!(
            "The impulse response carries {} frames, which is longer than the {MAX_IMPULSE_SECONDS} second limit",
            impulse_frames
        ));
    }
    let channels = dry.len().max(1);
    let frames = dry[0].len();
    let predelay = ((config.predelay_ms / 1000.0) * f64::from(rate)).round() as usize;

    let mut response: Vec<Vec<f64>> = Vec::with_capacity(impulse_channels);
    for index in 0..impulse_channels {
        let mut channel = impulse
            .channel(index)
            .into_iter()
            .map(|value| value as f64)
            .collect::<Vec<f64>>();
        if predelay > 0 {
            let mut padded = vec![0.0f64; predelay];
            padded.append(&mut channel);
            channel = padded;
        }
        response.push(channel);
    }

    let mut wet: Vec<Vec<f64>> = Vec::with_capacity(channels);
    let mut tail = 0usize;
    for index in 0..channels {
        let response = if response.len() == 1 {
            &response[0]
        } else {
            &response[index.min(response.len() - 1)]
        };
        let convolved = convolve(&dry[index], response);
        tail = convolved.len().saturating_sub(frames);
        wet.push(convolved);
    }
    Ok((wet, tail))
}

// ---------------------------------------------------------------------------
// The engine the operation runs
// ---------------------------------------------------------------------------

/// Apply the configured room to one programme.
///
/// The programme keeps its channel count: a mono track is reverberated in
/// mono, a stereo track in stereo. A track with more channels than that is
/// folded down to stereo, because the network is a stereo room.
pub fn apply(
    track: &Soundtrack,
    config: &ReverbConfig,
    impulse: Option<&Soundtrack>,
) -> R<(Soundtrack, ReverbReport)> {
    let rate = track.sample_rate;
    let channels = track.channels.max(1);
    let frames = track.frames();
    if frames == 0 {
        return Err("The audio track carries no frames".to_string());
    }
    if channels > 2 {
        return Err(format!(
            "The audio track carries {channels} channels; the reverb engine works in mono or stereo, so fold it down with `downmix`"
        ));
    }

    let dry: Vec<Vec<f64>> = (0..channels)
        .map(|index| {
            track
                .channel(index)
                .into_iter()
                .map(|value| value as f64)
                .collect()
        })
        .collect();

    let (mut wet, tail) = match config.engine {
        Engine::Algorithmic => algorithmic_wet(&dry, rate, config)?,
        Engine::Convolution => {
            let impulse = impulse.ok_or_else(|| {
                "The convolution engine needs an impulse response".to_string()
            })?;
            convolution_wet(&dry, rate, config, impulse)?
        }
    };

    let measured_rt60_s = measure_rt60(&wet, rate);

    let predelay = ((config.predelay_ms / 1000.0) * f64::from(rate)).round() as usize;
    wet = wet
        .iter()
        .map(|channel| pre_delay(channel, predelay))
        .collect();
    for channel in &mut wet {
        high_pass(channel, rate, config.low_cut_hz);
    }
    stereo_width(&mut wet, config.stereo_width);

    let wet_gain = 10f64.powf(config.reverb_gain_db / 20.0);
    let wet_peak = peak(&wet) * wet_gain;
    let mix = config.mix.clamp(0.0, 1.0);

    let out_frames = wet[0].len();
    let mut mixed: Vec<Vec<f64>> = Vec::with_capacity(channels);
    for index in 0..channels {
        let mut channel = vec![0.0f64; out_frames];
        for frame in 0..out_frames {
            let dry_value = dry[index].get(frame).copied().unwrap_or(0.0);
            let wet_value = wet[index][frame] * wet_gain;
            channel[frame] = (1.0 - mix) * dry_value + mix * wet_value;
        }
        mixed.push(channel);
    }

    let output_peak = peak(&mixed);
    let ceiling = 10f64.powf(config.peak_ceiling_db / 20.0);
    let ceiling_trim_db = if output_peak > ceiling && output_peak > 0.0 {
        let trim = ceiling / output_peak;
        for channel in &mut mixed {
            for value in channel.iter_mut() {
                *value *= trim;
            }
        }
        20.0 * trim.log10()
    } else {
        0.0
    };

    let mut samples = Vec::with_capacity(out_frames * channels);
    for frame in 0..out_frames {
        for channel in &mixed {
            samples.push(channel[frame] as f32);
        }
    }
    let mut output = Soundtrack::new(rate, channels, samples);
    output.language = track.language;
    output.name = track.name.clone();
    output.source_pcm_bits = track.source_pcm_bits;

    let report = ReverbReport {
        engine: config.engine.name().to_string(),
        room: config.room.name().to_string(),
        room_size: config.room_size,
        decay_s: config.decay_s,
        damping: config.damping,
        predelay_ms: config.predelay_ms,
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
        decay_tail_frames: tail,
        input_peak_dbfs: peak_dbfs(peak(&dry)),
        output_peak_dbfs: peak_dbfs(peak(&mixed)),
        wet_peak_dbfs: peak_dbfs(wet_peak),
        measured_rt60_s,
        ceiling_trim_db,
        impulse_response: None,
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

/// Read the request into a complete configuration.
fn request_of(input: &Value) -> R<Request> {
    refuse_unknown_keys(input)?;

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
    let workers = count_of(input, "workers")?.unwrap_or(0) as usize;
    if workers > 256 {
        return Err("the worker budget must be at most 256".to_string());
    }
    let track = match count_of(input, "track")? {
        Some(value) => Some(value as usize),
        None => None,
    };

    Ok(Request {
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
        workers,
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

    let (rendered, mut report) = apply(&track, &request.config, impulse)?;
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
/// A batch runs on as many workers as the request asks for, and every worker
/// writes its own delivery, so the results come back in the order the
/// sources were named whatever order the workers finished in.
fn run_batch(request: &Request, impulse: Option<&Soundtrack>) -> R<Vec<(Value, ReverbReport)>> {
    let total = request.sources.len();
    let workers = if request.workers == 0 {
        std::thread::available_parallelism()
            .map(|value| value.get())
            .unwrap_or(1)
    } else {
        request.workers
    }
    .clamp(1, total);

    if workers <= 1 {
        let mut out = Vec::with_capacity(total);
        for source in &request.sources {
            let output = output_for(source, request)?;
            out.push(process_source(source, &output, request, impulse)?);
        }
        return Ok(out);
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let batches: Vec<Vec<(usize, R<(Value, ReverbReport)>)>> = std::thread::scope(|scope| {
        let handles: Vec<_> = (0..workers)
            .map(|_| {
                scope.spawn(|| {
                    let mut mine = Vec::new();
                    loop {
                        let index = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        if index >= total {
                            break;
                        }
                        let source = &request.sources[index];
                        let outcome = output_for(source, request)
                            .and_then(|output| process_source(source, &output, request, impulse));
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
    Ok(out)
}

/// Run the reverb operation over the sources the request names.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let impulse = match &request.impulse_response {
        Some(path) => Some(read_impulse(path)?),
        None => None,
    };

    let documents = run_batch(&request, impulse.as_ref())?;

    let summary = json!({
        "processed": documents.len(),
        "engine": request.config.engine.name(),
        "room": request.config.room.name(),
        "files": documents.into_iter().map(|(document, _)| document).collect::<Vec<_>>(),
    });
    if let Some(path) = &request.report {
        write_report(path, &summary)?;
    }
    Ok(summary)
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
        let fast = convolve(&signal, &impulse);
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
}
