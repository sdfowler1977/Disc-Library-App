//! Flanger effect for audio and media.
//!
//! Everything here is plain safe Rust over the soundtrack types the product
//! already carries: there is no external program, no unsafe code, and the same
//! programme always produces the same output on every core count.
//!
//! The effect is the classic flanger. The input is mixed with a copy of
//! itself that has been delayed by a short, continuously swept delay, and the
//! delayed copy is fed back into itself so the sweep rings the way a flanger
//! does. A low-frequency oscillator moves the delay between a base delay and
//! that delay plus a sweep depth; the oscillator's rate, waveform, depth and
//! starting phase are the caller's to choose, as are the feedback the comb
//! returns and the balance between the dry programme and the flanged one.
//!
//! The delay is read with linear interpolation, so the sweep moves in
//! sub-sample steps and does not click. Every figure the caller can change is
//! smoothed as it moves, so a change made while the programme is playing
//! arrives without a step.
//!
//! The oscillator runs a quarter turn apart across the stereo field when the
//! channels are independent, so the two ears hear the sweep at different
//! moments and the programme opens and closes. Linked channels run the same
//! oscillator, so the programme widens and narrows as one.
//!
//! The programme keeps its frame count, its channel count and its video, so a
//! delivery stays in step with the picture it was cut with, and the source
//! file is never touched.
//!
//! # The figures and the references they carry
//!
//! Every figure below names the reference it is held to, and the engine holds
//! it to exactly that. A figure that names no reference is held to none, so
//! it runs over the whole finite range.
//!
//! - `rate_hz` is held to 0 Hz as its floor, because the oscillator advances
//!   by the rate reduced into one turn of the track's cycle, so every finite
//!   nonnegative rate is readable;
//! - `depth_ms` and `base_delay_ms` are held to 0 ms as their floor, because
//!   a delay cannot run backwards;
//! - `feedback` is held to 0 as its floor, because the comb's returned gain
//!   cannot be negative, and carries no ceiling, because `tanh` keeps every
//!   larger value inside the stable range;
//! - `mix` is held between 0 and 1, because 0 is the dry programme alone and
//!   1 is the flanged programme alone;
//! - `phase` is held between 0 and 1, because the oscillator's cycle is one
//!   turn and the starting phase is a position inside that turn;
//! - `stereo_spread` is held between 0 and 1, because 0 runs every channel
//!   on one oscillator and 1 sets the channels half a turn (180 degrees)
//!   apart;
//! - `output_gain_db` names no reference, so it runs over the whole finite
//!   range of decibels, and the peak ceiling is what holds the delivery
//!   down;
//! - `peak_ceiling_db` is held to 0 dBFS as its ceiling, because 0 dBFS is
//!   full scale and no delivery carries more than full scale;
//! - `smoothing_ms` is held to 0 ms as its floor, because 0 ms moves the
//!   figures at once.
//!
//! The operation at the foot of the module carries its requests and its
//! reports as JSON, so the command line, the RPC surface and the settings
//! panel all speak the same document.

use crate::audio_io;
use crate::audio_mastering::Soundtrack;
use crate::memory_budget::{BudgetPolicy, DispatchLease, ResourceMode};
use disc_library::audio_codecs::AudioFormat;
use disc_os_ffi::audio_out::AudioOutputSink;
use serde_json::{json, Map, Value};
use std::path::{Path, PathBuf};

pub type R<T> = Result<T, String>;

const PI: f64 = std::f64::consts::PI;

// ---------------------------------------------------------------------------
// The published constants of the effect
// ---------------------------------------------------------------------------

/// The number of frames the live preview pushes at a time.
const MONITOR_CHUNK_FRAMES: usize = 4_096;

// ---------------------------------------------------------------------------
// The shapes and the actions
// ---------------------------------------------------------------------------

/// The shape of the modulation oscillator.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Waveform {
    /// A raised cosine, the shape most flangers use.
    Sine,
    /// A triangle, which sweeps through the delay at a constant rate.
    Triangle,
}

impl Waveform {
    /// Every waveform the engine reads.
    pub const ALL: [Waveform; 2] = [Waveform::Sine, Waveform::Triangle];

    /// The name the request and the report carry.
    pub fn name(self) -> &'static str {
        match self {
            Waveform::Sine => "sine",
            Waveform::Triangle => "triangle",
        }
    }

    /// Read a waveform by name.
    pub fn parse(text: &str) -> Option<Waveform> {
        match text.trim().to_ascii_lowercase().as_str() {
            "sine" => Some(Waveform::Sine),
            "triangle" => Some(Waveform::Triangle),
            _ => None,
        }
    }

    /// The oscillator's value at `phase` turns into its cycle, in `[-1, 1]`.
    fn value(self, phase: f64) -> f64 {
        let turn = phase - phase.floor();
        match self {
            Waveform::Sine => (2.0 * PI * turn).sin(),
            Waveform::Triangle => 1.0 - 4.0 * (turn - 0.5).abs(),
        }
    }
}

/// What the operation does with the programme.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Action {
    /// Write the flanged programme to a new file.
    Render,
    /// Play the flanged programme out of the sound card.
    Monitor,
}

impl Action {
    /// Every action the operation reads.
    pub const ALL: [Action; 2] = [Action::Render, Action::Monitor];

    /// The name the request and the report carry.
    pub fn name(self) -> &'static str {
        match self {
            Action::Render => "render",
            Action::Monitor => "monitor",
        }
    }

    /// Read an action by name.
    pub fn parse(text: &str) -> Option<Action> {
        match text.trim().to_ascii_lowercase().as_str() {
            "render" => Some(Action::Render),
            "monitor" => Some(Action::Monitor),
            _ => None,
        }
    }
}

// ---------------------------------------------------------------------------
// The figures that describe the effect
// ---------------------------------------------------------------------------

/// The figures that describe the flanger.
#[derive(Debug, Clone, PartialEq)]
pub struct FlangerConfig {
    /// The rate of the modulation oscillator, in hertz.
    pub rate_hz: f64,
    /// The depth of the sweep, in milliseconds.
    pub depth_ms: f64,
    /// The delay the sweep runs between, in milliseconds.
    pub base_delay_ms: f64,
    /// How much of the delayed signal returns into the delay line.
    pub feedback: f64,
    /// The balance between the dry programme and the flanged one.
    pub mix: f64,
    /// The shape of the modulation oscillator.
    pub waveform: Waveform,
    /// Where the modulation oscillator starts, in turns of its cycle.
    pub phase: f64,
    /// Whether every channel runs the same oscillator.
    pub link_channels: bool,
    /// How far apart the channels' oscillators run, in turns at full width.
    pub stereo_spread: f64,
    /// The trim applied to the finished programme, in decibels.
    pub output_gain_db: f64,
    /// The peak the finished programme is held under, in decibels.
    pub peak_ceiling_db: f64,
    /// The time a figure takes to arrive at a new value, in milliseconds.
    pub smoothing_ms: f64,
}

impl Default for FlangerConfig {
    fn default() -> Self {
        Self {
            rate_hz: 0.5,
            depth_ms: 3.0,
            base_delay_ms: 1.0,
            feedback: 0.5,
            mix: 0.5,
            waveform: Waveform::Sine,
            phase: 0.0,
            link_channels: false,
            stereo_spread: 0.5,
            output_gain_db: 0.0,
            peak_ceiling_db: -1.0,
            smoothing_ms: 25.0,
        }
    }
}

// ---------------------------------------------------------------------------
// The delay line
// ---------------------------------------------------------------------------

/// A feed-forward comb filter with a swept, fractionally read delay.
///
/// The line holds the comb's own output, so the feedback the caller asks for
/// returns the delayed signal into the delay and the sweep rings.
#[derive(Debug, Clone)]
struct Comb {
    /// The delay line itself.
    line: Vec<f64>,
    /// Where the next sample is written.
    write: usize,
}

impl Comb {
    /// The length of the line that holds `max_delay_frames` of delay.
    ///
    /// The line carries three frames beyond the longest delay, so the read
    /// can reach the two frames it interpolates between, and never fewer than
    /// eight frames, so the interpolation always has both neighbours to read.
    fn length(max_delay_frames: usize) -> R<usize> {
        max_delay_frames
            .checked_add(3)
            .map(|len| len.max(8))
            .ok_or_else(|| "Flanger delay line length overflow".to_string())
    }

    /// Open a line that holds `max_delay_frames` of delay.
    fn new(max_delay_frames: usize) -> R<Self> {
        Ok(Self {
            line: try_vec_zeroed(Self::length(max_delay_frames)?, "flanger delay line")?,
            write: 0,
        })
    }

    /// Grow the line into a larger zeroed buffer while preserving all
    /// chronological delay history without a discontinuity.
    fn install_grown_line(&mut self, mut new_line: Vec<f64>) {
        let old_len = self.line.len();
        debug_assert!(new_line.len() > old_len);
        let tail = old_len - self.write;
        new_line[..tail].copy_from_slice(&self.line[self.write..old_len]);
        new_line[tail..old_len].copy_from_slice(&self.line[..self.write]);
        self.line = new_line;
        self.write = old_len;
    }

    /// The signal the line holds `delay_frames` frames behind the input.
    ///
    /// The read is interpolated between the two neighbouring frames, so the
    /// sweep moves in sub-sample steps. The read lands at least one frame
    /// behind the write, so it never reads the frame being written, and at
    /// most two frames before the end of the line, so it always has both of
    /// the frames it interpolates between.
    fn read(&self, delay_frames: f64) -> f64 {
        let length = self.line.len();
        let delay = delay_frames.clamp(1.0, (length - 2) as f64);
        let whole = delay.floor() as usize;
        let fraction = delay - whole as f64;
        let index = (self.write + length - (whole % length)) % length;
        let older = if index == 0 { length - 1 } else { index - 1 };
        self.line[index] * (1.0 - fraction) + self.line[older] * fraction
    }

    /// Run one sample through the comb and return the flanged signal.
    ///
    /// The line holds the values the comb has pushed, and what it returns is
    /// the value pushed `delay_frames` frames ago. What the comb pushes is
    /// the dry sample plus the returned value fed back, so the delay returns
    /// as a comb and the sweep rings the way a flanger does.
    fn process(&mut self, input: f64, delay_frames: f64, feedback: f64) -> f64 {
        let wet = self.read(delay_frames);
        let pushed = input + feedback_coefficient(feedback) * wet;
        self.line[self.write] = pushed;
        self.write = (self.write + 1) % self.line.len();
        wet
    }
}

// ---------------------------------------------------------------------------
// The figures one frame runs with
// ---------------------------------------------------------------------------

/// The figures the engine works with on one frame.
///
/// These are the request's figures after the smoother has moved them, and
/// they are the same for every channel, so linked channels stay locked
/// together and independent channels differ only in where their oscillator
/// stands.
#[derive(Debug, Clone, Copy)]
struct FrameParams {
    waveform: Waveform,
    base_delay_ms: f64,
    depth_ms: f64,
    feedback: f64,
    mix: f64,
    rate_hz: f64,
    gain: f64,
}

impl FrameParams {
    /// Move the working figures toward the request's figures.
    fn smooth_toward(&mut self, target: &FrameParams, coefficient: f64) {
        self.waveform = target.waveform;
        self.base_delay_ms += (target.base_delay_ms - self.base_delay_ms) * coefficient;
        self.depth_ms += (target.depth_ms - self.depth_ms) * coefficient;
        self.feedback += (target.feedback - self.feedback) * coefficient;
        self.mix += (target.mix - self.mix) * coefficient;
        self.rate_hz += (target.rate_hz - self.rate_hz) * coefficient;
        self.gain += (target.gain - self.gain) * coefficient;
    }
}

/// The request's figures, read into the shape the engine works with.
fn params_of(config: &FlangerConfig) -> FrameParams {
    FrameParams {
        waveform: config.waveform,
        base_delay_ms: config.base_delay_ms,
        depth_ms: config.depth_ms,
        feedback: config.feedback,
        mix: config.mix,
        rate_hz: config.rate_hz,
        gain: db_to_gain(config.output_gain_db),
    }
}

/// The linear factor of a trim in decibels.
///
/// The trim names no reference, so it runs over the whole finite range, and
/// the factor is saturated at the largest finite value rather than refused:
/// the peak ceiling is what holds the delivery down, and a saturated factor
/// still leaves every sample a finite number the ceiling can scale.
fn db_to_gain(db: f64) -> f64 {
    let gain = 10f64.powf(db / 20.0);
    if gain.is_finite() {
        gain
    } else {
        f64::MAX
    }
}

/// Scale a sample by the trim's factor, saturating at the largest finite
/// value.
///
/// A saturated sample is still a finite number, so the peak ceiling can
/// scale it back down instead of meeting a value it cannot divide.
fn scale(sample: f64, gain: f64) -> f64 {
    if sample == 0.0 {
        return 0.0;
    }
    let scaled = sample * gain;
    if scaled.is_finite() {
        scaled
    } else {
        f64::MAX.copysign(sample)
    }
}

/// How far the working figures move toward the request on each frame.
fn smoothing_coefficient(rate: u32, smoothing_ms: f64) -> f64 {
    if smoothing_ms <= 0.0 {
        return 1.0;
    }
    let frames = smoothing_ms * f64::from(rate) / 1_000.0;
    if frames <= 0.0 {
        return 1.0;
    }
    1.0 - (-1.0 / frames).exp()
}

/// Map the caller's non-negative feedback amount to a stable comb coefficient.
///
/// The request has no upper bound: `tanh` makes every finite input usable
/// while keeping the delayed contribution in the numerically stable feedback
/// range. The original value remains in the request and its report.
fn feedback_coefficient(feedback: f64) -> f64 {
    let coefficient = feedback.tanh();
    if coefficient < 1.0 {
        coefficient
    } else {
        // `tanh` is strictly below one for finite inputs mathematically, but
        // rounds to one once the input is large enough. Move only that rounded
        // endpoint down by one representable value so the feedback loop stays
        // contractive without restricting the requested value.
        f64::from_bits(1.0_f64.to_bits() - 1)
    }
}

/// Advance one oscillator by a rate that may be any finite non-negative value.
///
/// Reducing the frequency before adding it keeps phase finite even when the
/// user asks for a rate much larger than the track sample rate.
fn phase_step(rate_hz: f64, rate: u32) -> f64 {
    let sample_rate = f64::from(rate);
    rate_hz.rem_euclid(sample_rate) / sample_rate
}

/// The longest delay the sweep can reach, in frames.
///
/// The delay line is held in the host's addressable memory, so a sweep that
/// would need more frames than the host can address is refused rather than
/// attempted.
fn max_delay_frames(rate: u32, config: &FlangerConfig) -> R<usize> {
    if !config.base_delay_ms.is_finite() || config.base_delay_ms < 0.0 {
        return Err(format!(
            "base_delay_ms carries {}, which must be finite and at least 0",
            config.base_delay_ms
        ));
    }
    if !config.depth_ms.is_finite() || config.depth_ms < 0.0 {
        return Err(format!(
            "depth_ms carries {}, which must be finite and at least 0",
            config.depth_ms
        ));
    }
    let longest_ms = config.base_delay_ms + config.depth_ms;
    let frames = (longest_ms * f64::from(rate) / 1_000.0).ceil();
    let max_addressable = (isize::MAX as usize / size_of::<f64>()) as f64;
    if !longest_ms.is_finite() || !frames.is_finite() || frames > max_addressable {
        return Err("Flanger delay line length overflow".to_string());
    }
    // The line holds at least one frame, so the sweep always has a frame to
    // read.
    Ok((frames as usize).max(1))
}

/// How far ahead of the first channel the channel's oscillator stands, in
/// turns of its cycle.
///
/// The spread runs from one oscillator at 0 to half a turn (180 degrees) at
/// 1, so the two ears hear the sweep at opposite ends of the cycle.
fn phase_offset(config: &FlangerConfig, channel: usize) -> f64 {
    if config.link_channels {
        return 0.0;
    }
    channel as f64 * config.stereo_spread * 0.5
}

// ---------------------------------------------------------------------------
// The state one channel carries
// ---------------------------------------------------------------------------

/// The state one channel carries from frame to frame.
#[derive(Debug, Clone)]
struct ChannelState {
    /// The delay line.
    comb: Comb,
    /// Where the modulation oscillator stands, in turns of its cycle.
    phase: f64,
    /// The shortest delay the sweep reached, in milliseconds.
    min_delay_ms: f64,
    /// The longest delay the sweep reached, in milliseconds.
    max_delay_ms: f64,
    /// The loudest flanged sample the channel carried.
    peak_wet: f64,
}

impl ChannelState {
    fn bank(rate: u32, config: &FlangerConfig, channels: usize) -> R<Vec<Self>> {
        let max_frames = max_delay_frames(rate, config)?;
        let mut states = try_vec_capacity(channels, "flanger channel states")?;
        for channel in 0..channels {
            let phase = config.phase + phase_offset(config, channel);
            states.push(Self {
                comb: Comb::new(max_frames)?,
                phase: phase - phase.floor(),
                min_delay_ms: f64::INFINITY,
                max_delay_ms: f64::NEG_INFINITY,
                peak_wet: 0.0,
            });
        }
        Ok(states)
    }

    fn bank_bytes_for_len(line_len: usize, channels: usize) -> R<usize> {
        line_len
            .checked_mul(size_of::<f64>())
            .and_then(|bytes| bytes.checked_add(size_of::<Self>()))
            .and_then(|bytes| bytes.checked_mul(channels))
            .ok_or_else(|| "Flanger delay line memory accounting overflow".to_string())
    }

    fn bank_bytes(rate: u32, config: &FlangerConfig, channels: usize) -> R<usize> {
        let line = Comb::length(max_delay_frames(rate, config)?)?;
        Self::bank_bytes_for_len(line, channels)
    }
}

/// Run one sample of one channel through the flanger.
///
/// The dry sample is mixed with the comb's output and the trim is applied, so
/// the caller receives the finished channel.
fn step_channel(state: &mut ChannelState, params: &FrameParams, rate: u32, input: f64) -> f64 {
    let oscillator = params.waveform.value(state.phase);
    let sweep = (oscillator + 1.0) * 0.5;
    let delay_ms = params.base_delay_ms + params.depth_ms * sweep;
    if delay_ms < state.min_delay_ms {
        state.min_delay_ms = delay_ms;
    }
    if delay_ms > state.max_delay_ms {
        state.max_delay_ms = delay_ms;
    }
    // The comb reads the past, so the delay holds at least one frame.
    let delay_frames = (delay_ms * f64::from(rate) / 1_000.0).max(1.0);
    let wet = state.comb.process(input, delay_frames, params.feedback);
    if wet.abs() > state.peak_wet {
        state.peak_wet = wet.abs();
    }
    state.phase = (state.phase + phase_step(params.rate_hz, rate)).rem_euclid(1.0);
    scale(input * (1.0 - params.mix) + wet * params.mix, params.gain)
}

/// Join every sibling even on failure. A partial set of results cannot be
/// published, and a second panic must not unwind the caller's thread scope.
fn join_workers<T>(handles: Vec<std::thread::ScopedJoinHandle<'_, T>>) -> R<Vec<T>> {
    let started = handles.len();
    let mut completed = Vec::with_capacity(started);
    for handle in handles {
        if let Ok(result) = handle.join() {
            completed.push(result);
        }
    }
    if completed.len() != started {
        return Err("A flanger worker panicked".to_owned());
    }
    Ok(completed)
}

/// A worker owns whole channels, including their feedback history. Output
/// planes stay in channel order regardless of which worker finishes first.
fn run_channels(
    states: &mut [ChannelState],
    planes: &mut [f64],
    limit: usize,
    run: impl Fn(usize, &mut ChannelState, &mut [f64]) + Sync,
) -> R<usize> {
    let channels = states.len();
    let frames = planes.len() / channels;
    // A worker carries whole channels, so at least one worker runs and no
    // more workers run than there are channels to carry.
    let workers = limit.clamp(1, channels);
    let group = |first: usize, states: &mut [ChannelState], planes: &mut [f64]| {
        for (offset, (state, out)) in states
            .iter_mut()
            .zip(planes.chunks_exact_mut(frames))
            .enumerate()
        {
            run(first + offset, state, out);
        }
    };
    if workers == 1 {
        group(0, states, planes);
        return Ok(1);
    }

    std::thread::scope(|scope| {
        let mut handles = try_vec_capacity(workers, "flanger worker handles")?;
        let mut remaining_states = states;
        let mut remaining_planes = planes;
        let mut first = 0;
        for index in 0..workers {
            let count = channels / workers + usize::from(index < channels % workers);
            let (bank, rest) = remaining_states.split_at_mut(count);
            let (out, tail) = remaining_planes.split_at_mut(count * frames);
            remaining_states = rest;
            remaining_planes = tail;
            match std::thread::Builder::new().spawn_scoped(scope, move || group(first, bank, out)) {
                Ok(handle) => handles.push(handle),
                Err(error) => {
                    join_workers(handles)?;
                    return Err(format!("Cannot start flanger channel worker: {error}"));
                }
            }
            first += count;
        }
        Ok(join_workers(handles)?.len())
    })
}

// ---------------------------------------------------------------------------
// The engine
// ---------------------------------------------------------------------------

/// The flanger, ready to run over a programme.
///
/// The engine carries the request's figures and the figures it is working
/// with right now; the two meet over the smoothing time, so a figure changed
/// while the programme plays arrives without a step.
pub struct FlangerEngine {
    /// The figures the caller asked for.
    config: FlangerConfig,
    /// The figures the engine is working with right now.
    current: FrameParams,
    /// How far the working figures move toward the request on each frame.
    coefficient: f64,
    /// The rate the programme runs at.
    rate: u32,
    /// The state each channel carries.
    states: Vec<ChannelState>,
    /// Reused for each bounded chunk, including the last partial chunk.
    params: Vec<FrameParams>,
    planes: Vec<f64>,
    worker_limit: usize,
    workers_used: usize,
    /// The loudest dry sample the engine carried.
    peak_dry: f64,
    /// The number of frames the engine has run.
    frames_seen: u64,
}

impl FlangerEngine {
    /// Open a flanger over a programme of `channels` channels at `rate` hertz.
    pub fn new(rate: u32, channels: usize, config: &FlangerConfig) -> R<Self> {
        if rate == 0 {
            return Err("The audio track carries a sample rate of zero".to_string());
        }
        // A programme carries at least one channel, so the engine never
        // divides by a channel count of zero.
        let channels = channels.max(1);
        let params = params_of(config);
        let coefficient = smoothing_coefficient(rate, config.smoothing_ms);
        let samples = MONITOR_CHUNK_FRAMES
            .checked_mul(channels)
            .ok_or_else(|| "Live flanger chunk size overflow".to_string())?;
        Ok(Self {
            config: config.clone(),
            current: params,
            coefficient,
            rate,
            states: ChannelState::bank(rate, config, channels)?,
            params: try_vec_capacity(MONITOR_CHUNK_FRAMES, "flanger frame parameters")?,
            planes: try_vec_zeroed(samples, "live flanger channel buffers")?,
            worker_limit: crate::memory_budget::host_cpu_cores(),
            workers_used: 0,
            peak_dry: 0.0,
            frames_seen: 0,
        })
    }

    /// The figures the engine is working with right now.
    pub fn config(&self) -> &FlangerConfig {
        &self.config
    }

    /// Current length of each channel's delay line, in frames.
    fn delay_line_len(&self) -> usize {
        self.states
            .iter()
            .map(|state| state.comb.line.len())
            .min()
            .unwrap_or(0)
    }

    /// Take on new figures, growing every channel's delay line if the new
    /// delay exceeds current capacity, so the engine moves smoothly toward the
    /// new figures without clamping or discontinuity.
    pub fn apply(&mut self, config: &FlangerConfig) -> R<()> {
        let needed_frames = max_delay_frames(self.rate, config)?;
        let needed_len = Comb::length(needed_frames)?;
        let grow_count = self
            .states
            .iter()
            .filter(|state| state.comb.line.len() < needed_len)
            .count();
        if grow_count > 0 {
            // Allocate every grown buffer before installing any of them so a
            // failed allocation leaves the live engine untouched.
            let mut grown = try_vec_capacity(grow_count, "flanger delay line set")?;
            for _ in 0..grow_count {
                grown.push(try_vec_zeroed(needed_len, "flanger delay line")?);
            }
            let mut iter = grown.into_iter();
            for state in &mut self.states {
                if state.comb.line.len() < needed_len {
                    if let Some(new_line) = iter.next() {
                        state.comb.install_grown_line(new_line);
                    }
                }
            }
        }
        self.config = config.clone();
        self.coefficient = smoothing_coefficient(self.rate, config.smoothing_ms);
        Ok(())
    }

    /// Run one block of the programme through the flanger.
    ///
    /// The block holds interleaved samples, `channels` to a frame, and the
    /// flanged programme is written back into it.
    pub fn process_block(&mut self, block: &mut [f64]) -> R<usize> {
        let channels = self.states.len();
        if channels == 0 {
            return Err("The flanger carries no channels".to_string());
        }
        if block.len() % channels != 0 {
            return Err(format!(
                "The block of {} samples does not divide into {channels} channel frames",
                block.len()
            ));
        }
        let frames = block.len() / channels;
        let target = params_of(&self.config);
        for chunk in block.chunks_mut(MONITOR_CHUNK_FRAMES * channels) {
            let count = chunk.len() / channels;
            // Advance smoothing exactly once per frame, shared by all channels.
            self.params.clear();
            for _ in 0..count {
                self.current.smooth_toward(&target, self.coefficient);
                self.params.push(self.current);
            }
            let planes = &mut self.planes[..chunk.len()];
            let used = run_channels(
                &mut self.states,
                planes,
                self.worker_limit,
                |channel, state, out| {
                    for (frame, value) in out.iter_mut().enumerate() {
                        let dry = chunk[frame * channels + channel];
                        *value = step_channel(state, &self.params[frame], self.rate, dry);
                    }
                },
            )?;
            self.workers_used = self.workers_used.max(used);
            for (frame, samples) in chunk.chunks_exact_mut(channels).enumerate() {
                for (channel, sample) in samples.iter_mut().enumerate() {
                    self.peak_dry = self.peak_dry.max(sample.abs());
                    *sample = planes[channel * count + frame];
                }
            }
        }
        self.frames_seen += frames as u64;
        Ok(frames)
    }

    /// The number of frames the engine has run.
    pub fn frames_seen(&self) -> u64 {
        self.frames_seen
    }

    /// The loudest dry sample the engine carried.
    pub fn peak_dry(&self) -> f64 {
        self.peak_dry
    }

    /// The loudest flanged sample the engine carried.
    pub fn peak_wet(&self) -> f64 {
        self.states
            .iter()
            .map(|state| state.peak_wet)
            .fold(0.0f64, f64::max)
    }

    /// The shortest and the longest delay the sweep reached, in milliseconds.
    pub fn delay_span_ms(&self) -> (f64, f64) {
        let mut shortest = f64::INFINITY;
        let mut longest = f64::NEG_INFINITY;
        for state in &self.states {
            if state.min_delay_ms < shortest {
                shortest = state.min_delay_ms;
            }
            if state.max_delay_ms > longest {
                longest = state.max_delay_ms;
            }
        }
        if !shortest.is_finite() {
            shortest = 0.0;
        }
        if !longest.is_finite() {
            longest = 0.0;
        }
        (shortest, longest)
    }
}

// ---------------------------------------------------------------------------
// The report
// ---------------------------------------------------------------------------

/// What the flanger did to one programme.
#[derive(Debug, Clone)]
pub struct FlangerReport {
    /// The number of channels the programme carried.
    pub channels: usize,
    /// The rate the programme ran at.
    pub sample_rate: u32,
    /// The number of frames the programme arrived with.
    pub input_frames: usize,
    /// The number of frames the delivery carries.
    pub output_frames: usize,
    /// The loudest dry sample the programme carried.
    pub input_peak_dbfs: f64,
    /// The loudest sample the delivery carries.
    pub output_peak_dbfs: f64,
    /// The loudest flanged sample the engine produced.
    pub wet_peak_dbfs: f64,
    /// The shortest delay the sweep reached, in milliseconds.
    pub min_delay_ms: f64,
    /// The longest delay the sweep reached, in milliseconds.
    pub max_delay_ms: f64,
    /// The trim the peak ceiling applied, in decibels.
    pub ceiling_trim_db: f64,
    /// Whether the delivery carried the source's video through.
    pub video_preserved: bool,
    /// The resource mode the render ran under.
    pub resource_mode: String,
    /// The number of CPU cores the render used.
    pub workers: usize,
}

impl FlangerReport {
    /// The report as the operation's document.
    pub fn to_json(&self) -> Value {
        json!({
            "channels": self.channels,
            "sample_rate": self.sample_rate,
            "input_frames": self.input_frames,
            "output_frames": self.output_frames,
            "input_peak_dbfs": self.input_peak_dbfs,
            "output_peak_dbfs": self.output_peak_dbfs,
            "wet_peak_dbfs": self.wet_peak_dbfs,
            "min_delay_ms": self.min_delay_ms,
            "max_delay_ms": self.max_delay_ms,
            "ceiling_trim_db": self.ceiling_trim_db,
            "video_preserved": self.video_preserved,
            "resource_mode": self.resource_mode,
            "workers": self.workers,
        })
    }
}

/// What the live preview heard.
#[derive(Debug, Clone)]
pub struct MonitorReport {
    /// The backend that took the sound.
    pub backend: String,
    /// Whether the backend was the native device.
    pub hardware_active: bool,
    /// The number of samples the preview wrote.
    pub samples_written: u64,
    /// The rate the preview ran at.
    pub sample_rate: u32,
    /// The number of channels the preview carried.
    pub channels: usize,
    /// The number of frames the preview read.
    pub frames_in: u64,
    /// The loudest sample the preview carried.
    pub peak_dbfs: f64,
    /// Peak of the input signal before mixing.
    pub input_peak_dbfs: f64,
    /// Peak of the delayed signal before mixing.
    pub wet_peak_dbfs: f64,
    /// Shortest delay reached during playback, in milliseconds.
    pub min_delay_ms: f64,
    /// Longest delay reached during playback, in milliseconds.
    pub max_delay_ms: f64,
    /// The resource mode the preview ran under.
    pub resource_mode: String,
    /// The number of CPU cores the preview used.
    pub workers: usize,
}

impl MonitorReport {
    /// The report as the operation's document.
    pub fn to_json(&self) -> Value {
        json!({
            "backend": self.backend,
            "hardware_active": self.hardware_active,
            "samples_written": self.samples_written,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "frames_in": self.frames_in,
            "peak_dbfs": self.peak_dbfs,
            "input_peak_dbfs": self.input_peak_dbfs,
            "wet_peak_dbfs": self.wet_peak_dbfs,
            "min_delay_ms": self.min_delay_ms,
            "max_delay_ms": self.max_delay_ms,
            "resource_mode": self.resource_mode,
            "workers": self.workers,
        })
    }
}

// ---------------------------------------------------------------------------
// The offline render
// ---------------------------------------------------------------------------

/// Apply the flanger to one programme, keeping the frame count.
///
/// The programme's channels are independent, so they are rendered across
/// `workers` CPU cores and assembled in channel order; the result is the
/// same on every core count.
pub fn apply_with_policy(
    track: &Soundtrack,
    config: &FlangerConfig,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<(Soundtrack, FlangerReport)> {
    let rate = track.sample_rate;
    if rate == 0 {
        return Err("The audio track carries a sample rate of zero".to_string());
    }
    // A programme carries at least one channel, so the render never divides
    // by a channel count of zero.
    let channels = track.channels.max(1);
    let frames = track.frames();
    if frames == 0 {
        return Err("The audio track carries no frames".to_string());
    }

    // The caller retains the decoded source. Read it directly and reserve all
    // additional storage before allocating either full-length buffer.
    let sample_count = frames
        .checked_mul(channels)
        .ok_or_else(|| "Flanger sample count overflow".to_string())?;
    let state_bytes = ChannelState::bank_bytes(rate, config, channels)?;
    let working_bytes = sample_count
        .checked_mul(size_of::<f64>() + size_of::<f32>())
        .and_then(|bytes| bytes.checked_add(state_bytes))
        .ok_or_else(|| "Flanger working-set byte count overflow".to_string())?;
    let _lease = reserve_for_policy(policy, working_bytes as u64, "offline flanger render")?;

    let mut states = ChannelState::bank(rate, config, channels)?;
    let mut mixed = try_vec_zeroed(sample_count, "flanger channel buffers")?;
    let params = params_of(config);
    let channel_workers = run_channels(
        &mut states,
        &mut mixed,
        effective_workers(workers, policy),
        |channel, state, out| {
            for (frame, sample) in out.iter_mut().enumerate() {
                let dry = f64::from(track.samples[frame * channels + channel]);
                *sample = step_channel(state, &params, rate, dry);
            }
        },
    )?;

    let peak_in = peak(&track.samples[..sample_count]);
    let peak_mixed = mixed
        .iter()
        .fold(0.0f64, |peak, sample| peak.max(sample.abs()));
    let peak_wet = states
        .iter()
        .map(|state| state.peak_wet)
        .fold(0.0f64, f64::max);
    let ceiling = 10f64.powf(config.peak_ceiling_db / 20.0);
    let trim = if peak_mixed > ceiling {
        ceiling / peak_mixed
    } else {
        1.0
    };
    let ceiling_trim_db = if trim > 0.0 {
        20.0 * trim.log10()
    } else {
        // The trim underflowed to zero against a saturated peak, so the trim
        // is reported from the ceiling and the peak in decibels, which stay
        // finite.
        config.peak_ceiling_db - 20.0 * peak_mixed.log10()
    };

    let mut samples = try_vec_capacity(sample_count, "flanger delivery")?;
    for frame in 0..frames {
        for channel in mixed.chunks_exact(frames) {
            samples.push((channel[frame] * trim) as f32);
        }
    }
    let peak_out = peak(&samples);
    let mut output = Soundtrack::new(rate, channels, samples);
    output.language = track.language;
    output.name = track.name.clone();
    output.source_pcm_bits = track.source_pcm_bits;
    output.source_pcm_float = track.source_pcm_float;

    let (min_delay_ms, max_delay_ms) = {
        let mut shortest = f64::INFINITY;
        let mut longest = f64::NEG_INFINITY;
        for state in &states {
            if state.min_delay_ms < shortest {
                shortest = state.min_delay_ms;
            }
            if state.max_delay_ms > longest {
                longest = state.max_delay_ms;
            }
        }
        (shortest, longest)
    };

    let report = FlangerReport {
        channels,
        sample_rate: rate,
        input_frames: frames,
        output_frames: frames,
        input_peak_dbfs: peak_dbfs(peak_in),
        output_peak_dbfs: peak_dbfs(peak_out),
        wet_peak_dbfs: peak_dbfs(peak_wet),
        min_delay_ms,
        max_delay_ms,
        ceiling_trim_db,
        video_preserved: false,
        resource_mode: policy.mode.key().to_string(),
        workers: channel_workers,
    };
    Ok((output, report))
}

// ---------------------------------------------------------------------------
// The live preview
// ---------------------------------------------------------------------------

/// The live preview, which streams the programme out of the sound card.
pub struct FlangerMonitor {
    /// The engine the programme runs through.
    engine: FlangerEngine,
    /// The sound card the programme is written to.
    sink: AudioOutputSink,
    /// The rate the programme runs at.
    rate: u32,
    /// The number of channels the programme carries.
    channels: usize,
    /// The chunk of PCM waiting to be written.
    pcm: Vec<i16>,
    /// The lease against the memory budget.
    lease: Option<DispatchLease>,
    /// The resource policy governing dynamic delay-line growth.
    policy: BudgetPolicy,
    /// Fixed chunk/PCM bytes held by the live preview.
    fixed_bytes: usize,
    /// Delay-line bytes currently reserved in `lease`.
    state_bytes: usize,
    /// The resource mode the preview runs under.
    resource_mode: String,
    /// The loudest sample the preview carried.
    peak: f64,
    /// The figures the request named, which keep their own values.
    owned: Vec<String>,
}

impl FlangerMonitor {
    /// Open a live preview under an explicit resource policy.
    pub fn new_with_policy(
        rate: u32,
        channels: usize,
        config: &FlangerConfig,
        allow_hardware: bool,
        policy: &BudgetPolicy,
        workers: usize,
    ) -> R<Self> {
        // A programme carries at least one channel, so the preview never
        // divides by a channel count of zero.
        let channels = channels.max(1);
        if channels > usize::from(u16::MAX) {
            // The sink writes a 16-bit channel count, so the preview cannot
            // carry more channels than that count can name.
            return Err(format!(
                "The live preview cannot monitor {channels} channels (maximum is {})",
                u16::MAX
            ));
        }
        let pcm_cap = MONITOR_CHUNK_FRAMES
            .checked_mul(channels)
            .ok_or_else(|| "Live flanger PCM chunk size overflow".to_string())?;
        let state_bytes = ChannelState::bank_bytes(rate, config, channels)?;
        // Interleaved input, worker output planes and the sink's PCM chunk
        // overlap. All three are bounded independently of programme length.
        let fixed_bytes = pcm_cap
            .checked_mul(2 * size_of::<f64>() + size_of::<i16>())
            .and_then(|bytes| bytes.checked_add(MONITOR_CHUNK_FRAMES * size_of::<FrameParams>()))
            .ok_or_else(|| "Live flanger memory accounting overflow".to_string())?;
        let total_bytes = fixed_bytes
            .checked_add(state_bytes)
            .ok_or_else(|| "Live flanger memory accounting overflow".to_string())?;
        let lease = reserve_for_policy(policy, total_bytes as u64, "live flanger preview")?;
        let mut engine = FlangerEngine::new(rate, channels, config)?;
        engine.worker_limit = effective_workers(workers, policy);
        let sink = AudioOutputSink::open(rate, allow_hardware);
        let owned = named_fields(config);
        let mut pcm = Vec::new();
        pcm.try_reserve_exact(pcm_cap)
            .map_err(|error| format!("Could not allocate the live flanger PCM chunk: {error}"))?;
        Ok(Self {
            engine,
            sink,
            rate,
            channels,
            pcm,
            lease,
            policy: policy.clone(),
            fixed_bytes,
            state_bytes,
            resource_mode: policy.mode.key().to_string(),
            peak: 0.0,
            owned,
        })
    }

    /// The figures the preview is working with right now.
    pub fn config(&self) -> &FlangerConfig {
        self.engine.config()
    }

    /// Take on new figures, resizing the memory budget lease and growing the
    /// delay lines if needed so the engine moves toward the new figures
    /// smoothly without clamping.
    pub fn apply(&mut self, config: &FlangerConfig) -> R<()> {
        let needed_frames = max_delay_frames(self.rate, config)?;
        let needed_len = Comb::length(needed_frames)?;
        if needed_len > self.engine.delay_line_len() {
            let new_state_bytes = ChannelState::bank_bytes_for_len(needed_len, self.channels)?;
            let new_total_bytes = self
                .fixed_bytes
                .checked_add(new_state_bytes)
                .ok_or_else(|| "Live flanger memory accounting overflow".to_string())?;
            let previous_total_bytes = self.fixed_bytes + self.state_bytes;
            resize_for_policy(
                &self.policy,
                &mut self.lease,
                new_total_bytes as u64,
                "live flanger preview",
            )?;
            if let Err(error) = self.engine.apply(config) {
                if let Some(active) = self.lease.as_mut() {
                    let _ = active.resize(&self.policy, previous_total_bytes as u64);
                }
                return Err(error);
            }
            self.state_bytes = new_state_bytes;
            Ok(())
        } else {
            self.engine.apply(config)
        }
    }

    /// Run one block of the programme through the flanger and write it out.
    pub fn push(&mut self, block: &mut [f64]) -> R<usize> {
        let frames = self.engine.process_block(block)?;
        self.write(block, frames);
        Ok(frames)
    }

    /// Report what was heard.
    pub fn finish(&mut self) -> R<MonitorReport> {
        let stats = self.sink.stats();
        let (min_delay_ms, max_delay_ms) = self.engine.delay_span_ms();
        Ok(MonitorReport {
            backend: stats.backend,
            hardware_active: stats.hardware_active,
            samples_written: stats.samples_written,
            sample_rate: self.rate,
            channels: self.channels,
            frames_in: self.engine.frames_seen(),
            peak_dbfs: peak_dbfs(self.peak),
            input_peak_dbfs: peak_dbfs(self.engine.peak_dry()),
            wet_peak_dbfs: peak_dbfs(self.engine.peak_wet()),
            min_delay_ms,
            max_delay_ms,
            resource_mode: self.resource_mode.clone(),
            workers: self.engine.workers_used,
        })
    }

    /// Write a block of the flanged programme to the sound card.
    fn write(&mut self, block: &[f64], frames: usize) {
        let channels = self.channels;
        let mut start = 0usize;
        while start < frames {
            let end = (start + MONITOR_CHUNK_FRAMES).min(frames);
            self.pcm.clear();
            for frame in start..end {
                for channel in 0..channels {
                    // The sink writes full-scale PCM, so the value is held
                    // between minus one and one.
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
// The request
// ---------------------------------------------------------------------------

/// The fields the operation reads.
pub const FIELDS: &[&str] = &[
    "action",
    "source",
    "sources",
    "output",
    "output_directory",
    "report",
    "name_template",
    "rate_hz",
    "depth_ms",
    "base_delay_ms",
    "feedback",
    "mix",
    "waveform",
    "phase",
    "link_channels",
    "stereo_spread",
    "output_gain_db",
    "peak_ceiling_db",
    "smoothing_ms",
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

/// The fields that describe the effect, and the order the report carries them.
pub const CONFIG_FIELDS: &[&str] = &[
    "rate_hz",
    "depth_ms",
    "base_delay_ms",
    "feedback",
    "mix",
    "waveform",
    "phase",
    "link_channels",
    "stereo_spread",
    "output_gain_db",
    "peak_ceiling_db",
    "smoothing_ms",
];

/// The fields a saved settings document may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "rate_hz",
    "depth_ms",
    "base_delay_ms",
    "feedback",
    "mix",
    "waveform",
    "phase",
    "link_channels",
    "stereo_spread",
    "output_gain_db",
    "peak_ceiling_db",
    "smoothing_ms",
    "name_template",
    "format",
    "bitrate_kbps",
    "downmix",
    "overwrite",
    "strip_metadata",
    "hardware",
    "workers",
    "resource_mode",
];

/// The request the operation runs.
struct Request {
    action: Action,
    sources: Vec<PathBuf>,
    output: Option<PathBuf>,
    output_directory: Option<PathBuf>,
    report: Option<PathBuf>,
    name_template: String,
    config: FlangerConfig,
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
                    Err(format!(
                        "{key} carries {value}, which is not a whole number"
                    ))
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
        "Unknown flanger_effect field {}. It reads {}.",
        unknown.join(", "),
        FIELDS.join(", ")
    ))
}

/// Refuse a path that climbs out of its own directory, so a request cannot
/// reach outside the tree it names.
fn refuse_traversal(path: &Path, subject: &str) -> R<()> {
    crate::audio_io::refuse_parent_dir_segments(path, subject)
}

/// Refuse a number below the floor the engine accepts.
///
/// The floor names a physical fact the figure cannot cross: zero hertz for a
/// rate, zero milliseconds for a length, zero for a returned gain.
fn number_at_least(value: f64, key: &str, low: f64) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{key} carries a number that is not finite"));
    }
    if value < low {
        return Err(format!(
            "{key} carries {value}, which is below the minimum {low}"
        ));
    }
    Ok(value)
}

/// Refuse a number above the ceiling the engine accepts.
///
/// The ceiling names a physical fact the figure cannot cross: 0 dBFS is full
/// scale, and no delivery carries more than full scale.
fn number_at_most(value: f64, key: &str, high: f64) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{key} carries a number that is not finite"));
    }
    if value > high {
        return Err(format!(
            "{key} carries {value}, which is above the maximum {high}"
        ));
    }
    Ok(value)
}

/// Refuse a number that is not finite.
///
/// The figure names no reference, so the whole finite range is readable.
fn number_finite(value: f64, key: &str) -> R<f64> {
    if !value.is_finite() {
        return Err(format!("{key} carries a number that is not finite"));
    }
    Ok(value)
}

/// Refuse a number outside the range the engine accepts.
///
/// The range names the two ends the figure cannot cross: the dry programme
/// alone and the flanged programme alone, the oscillator's one turn, and the
/// spread between one oscillator and half a turn.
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

/// Read the figures the request names into a complete configuration.
fn config_of(input: &Value) -> R<FlangerConfig> {
    let waveform = match text_of(input, "waveform")? {
        Some(text) => Waveform::parse(&text).ok_or_else(|| {
            format!(
                "Unknown waveform {text:?}. It reads {}.",
                Waveform::ALL
                    .iter()
                    .map(|waveform| waveform.name())
                    .collect::<Vec<_>>()
                    .join(", ")
            )
        })?,
        None => Waveform::Sine,
    };

    let mut config = FlangerConfig {
        waveform,
        ..FlangerConfig::default()
    };
    if let Some(value) = number_of(input, "rate_hz")? {
        config.rate_hz = number_at_least(value, "rate_hz", 0.0)?;
    }
    if let Some(value) = number_of(input, "depth_ms")? {
        config.depth_ms = number_at_least(value, "depth_ms", 0.0)?;
    }
    if let Some(value) = number_of(input, "base_delay_ms")? {
        config.base_delay_ms = number_at_least(value, "base_delay_ms", 0.0)?;
    }
    if let Some(value) = number_of(input, "feedback")? {
        config.feedback = number_at_least(value, "feedback", 0.0)?;
    }
    if let Some(value) = number_of(input, "mix")? {
        config.mix = number_in_range(value, "mix", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "phase")? {
        config.phase = number_in_range(value, "phase", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "stereo_spread")? {
        config.stereo_spread = number_in_range(value, "stereo_spread", 0.0, 1.0)?;
    }
    if let Some(value) = number_of(input, "output_gain_db")? {
        config.output_gain_db = number_finite(value, "output_gain_db")?;
    }
    if let Some(value) = number_of(input, "peak_ceiling_db")? {
        config.peak_ceiling_db = number_at_most(value, "peak_ceiling_db", 0.0)?;
    }
    if let Some(value) = number_of(input, "smoothing_ms")? {
        config.smoothing_ms = number_at_least(value, "smoothing_ms", 0.0)?;
    }
    config.link_channels = flag_of(input, "link_channels", config.link_channels)?;
    Ok(config)
}

/// The figures as the request fields that describe them.
fn config_to_map(config: &FlangerConfig) -> Map<String, Value> {
    let mut map = Map::new();
    map.insert("rate_hz".into(), json!(config.rate_hz));
    map.insert("depth_ms".into(), json!(config.depth_ms));
    map.insert("base_delay_ms".into(), json!(config.base_delay_ms));
    map.insert("feedback".into(), json!(config.feedback));
    map.insert("mix".into(), json!(config.mix));
    map.insert("waveform".into(), json!(config.waveform.name()));
    map.insert("phase".into(), json!(config.phase));
    map.insert("link_channels".into(), json!(config.link_channels));
    map.insert("stereo_spread".into(), json!(config.stereo_spread));
    map.insert("output_gain_db".into(), json!(config.output_gain_db));
    map.insert("peak_ceiling_db".into(), json!(config.peak_ceiling_db));
    map.insert("smoothing_ms".into(), json!(config.smoothing_ms));
    map
}

/// The figures the settings panel holds, or nothing when it holds none.
///
/// The panel holds no figures until the user saves them, so the row the
/// program ships with is not a set of figures the user chose and never stands
/// against a request.
fn saved_row() -> Map<String, Value> {
    let Ok(settings) = crate::engine_cli::runtime_settings() else {
        return Map::new();
    };
    let Ok((saved, origin)) = settings.get_with_origin("flanger_effect") else {
        return Map::new();
    };
    if origin == crate::settings_registry::Origin::BuiltInDefault {
        return Map::new();
    }
    let Some(text) = saved.as_text() else {
        return Map::new();
    };
    crate::engine_cli::operation_defaults("flanger_effect", text).unwrap_or_default()
}

/// The figures the program ships with.
fn built_in_row() -> Map<String, Value> {
    crate::settings_registry::OPERATIONS
        .iter()
        .find(|(name, _, _)| *name == "flanger_effect")
        .and_then(|(_, _, defaults)| serde_json::from_str(defaults).ok())
        .unwrap_or_default()
}

/// The figures the request named itself.
///
/// The panel's row over the row the program ships with is the set of figures
/// the request would have run without the caller's own words, so every figure
/// where the request's configuration differs from it was named by the caller,
/// and the caller keeps it.
fn named_fields(config: &FlangerConfig) -> Vec<String> {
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

/// The figures the settings panel holds, read over the figures the request
/// named.
///
/// The live preview reads them between blocks, so a figure changed in the
/// panel while a programme plays takes effect at once and arrives without a
/// step. A figure the request named is the request's to decide and keeps its
/// value.
fn panel_config(base: &FlangerConfig, owned: &[String]) -> Option<FlangerConfig> {
    let saved = saved_row();
    if saved.is_empty() {
        return None;
    }
    let mut input = config_to_map(base);
    for (key, value) in &saved {
        if !CONFIG_FIELDS.contains(&key.as_str()) {
            continue;
        }
        if owned.iter().any(|field| field == key) {
            continue;
        }
        input.insert(key.clone(), value.clone());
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
    if action == Action::Render
        && output.is_none()
        && output_directory.is_none()
        && sources.len() > 1
    {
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
        Some(value) => usize::try_from(value).map_err(|_| {
            format!("workers carries {value}, which exceeds host addressable range")
        })?,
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

/// Reuse the decoded allocation. Each stereo pair ends before the next
/// unread source frame, even for a three-channel input.
fn fold_to_stereo(track: &mut Soundtrack) {
    if track.channels <= 2 {
        return;
    }
    let frames = track.frames();
    for frame in 0..frames {
        let start = frame * track.channels;
        let sum: f32 = track.samples[start..start + track.channels].iter().sum();
        let value = sum / track.channels as f32;
        track.samples[frame * 2..frame * 2 + 2].fill(value);
    }
    track.samples.truncate(frames * 2);
    track.channels = 2;
    track.channel_mask = None;
    track.source_f64_samples = None;
}

/// Keep the decoded samples accounted for until their replacements have
/// been written. A rendered track has at most as many samples as its input.
fn reserve_audio(policy: &BudgetPolicy, tracks: &[Soundtrack]) -> R<Option<DispatchLease>> {
    let bytes = tracks
        .iter()
        .try_fold(0usize, |bytes, track| {
            let pcm = track.samples.capacity().checked_mul(size_of::<f32>())?;
            let exact = track
                .source_f64_samples
                .as_ref()
                .map_or(0, Vec::capacity)
                .checked_mul(size_of::<f64>())?;
            bytes.checked_add(pcm)?.checked_add(exact)
        })
        .ok_or_else(|| "Flanger source memory accounting overflow".to_string())?;
    reserve_for_policy(policy, bytes as u64, "decoded flanger audio")
}

/// The loudest sample a set of samples carries.
fn peak(samples: &[f32]) -> f64 {
    let mut loudest = 0.0f64;
    for value in samples {
        let absolute = f64::from(value.abs());
        if absolute > loudest {
            loudest = absolute;
        }
    }
    loudest
}

/// The level of a peak, in decibels below full scale.
///
/// A peak at or below 1e-9 is reported as -96 dBFS, which is the level of
/// the least significant bit of a 16-bit sample.
fn peak_dbfs(value: f64) -> f64 {
    if value <= 1e-9 {
        -96.0
    } else {
        20.0 * value.log10()
    }
}

fn try_vec_capacity<T>(len: usize, what: &str) -> R<Vec<T>> {
    let mut buffer = Vec::new();
    buffer
        .try_reserve_exact(len)
        .map_err(|error| format!("Could not allocate the {what}: {error}"))?;
    Ok(buffer)
}

fn try_vec_zeroed(len: usize, what: &str) -> R<Vec<f64>> {
    let mut buffer = try_vec_capacity(len, what)?;
    buffer.resize(len, 0.0);
    Ok(buffer)
}

/// Resolve the effective worker count for `policy`, honoring an explicit
/// non-zero `requested` count without artificial ceilings and defaulting to
/// the policy's multicore baseline when `requested == 0`.
fn effective_workers(requested: usize, policy: &BudgetPolicy) -> usize {
    if requested > 0 {
        requested
    } else {
        // A render needs at least one worker, so the baseline is never zero.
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

/// Batch workers do not inherit thread-local settings. Bind an explicit
/// request on the thread that reads, processes and writes this source.
fn request_budget(request: &Request) -> Option<crate::memory_budget::LocalBudgetGuard> {
    request.resource_mode.map(|mode| {
        crate::memory_budget::enter_local_config(crate::memory_budget::BudgetConfig {
            mode,
            ..crate::memory_budget::effective_config()
        })
    })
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
            "flanger_effect: {context} requires {host_bytes} bytes which exceeds the {} memory ceiling ({ceiling} bytes)",
            policy.mode.key()
        ));
    }
    if policy.capacity.system_available != 0 && host_bytes > policy.capacity.system_available {
        return Err(format!(
            "flanger_effect: {context} requires {host_bytes} bytes which exceeds currently available memory ({} bytes)",
            policy.capacity.system_available
        ));
    }
    crate::memory_budget::reserve_dispatch(policy, host_bytes, None)
        .map(Some)
        .map_err(|error| {
            format!(
                "flanger_effect: {context} exceeds {} memory budget: {error}",
                policy.mode.key()
            )
        })
}

/// Resize an active live-preview reservation against `policy` in
/// Standard/Performance modes while lifting software budget caps in YOLO mode.
fn resize_for_policy(
    policy: &BudgetPolicy,
    lease: &mut Option<DispatchLease>,
    host_bytes: u64,
    context: &str,
) -> R<()> {
    if policy.mode.is_yolo() || host_bytes == 0 {
        return Ok(());
    }
    let ceiling = policy.system_ceiling();
    if host_bytes > ceiling {
        return Err(format!(
            "flanger_effect: {context} requires {host_bytes} bytes which exceeds the {} memory ceiling ({ceiling} bytes)",
            policy.mode.key()
        ));
    }
    if policy.capacity.system_available != 0 && host_bytes > policy.capacity.system_available {
        return Err(format!(
            "flanger_effect: {context} requires {host_bytes} bytes which exceeds currently available memory ({} bytes)",
            policy.capacity.system_available
        ));
    }
    if let Some(active) = lease.as_mut() {
        active.resize(policy, host_bytes).map_err(|error| {
            format!(
                "flanger_effect: {context} exceeds {} memory budget: {error}",
                policy.mode.key()
            )
        })
    } else {
        *lease = reserve_for_policy(policy, host_bytes, context)?;
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

fn delivery_bytes(output: &Path) -> R<u64> {
    output.metadata().map(|meta| meta.len()).map_err(|error| {
        format!(
            "Cannot measure flanger output {}: {error}",
            output.display()
        )
    })
}

/// Flanger one source and write the delivery.
///
/// The delivery carries the source's video through untouched, so a picture
/// stays in step with the sound it was cut with.
fn process_source(
    source: &Path,
    output: &Path,
    request: &Request,
    policy: &BudgetPolicy,
    workers: usize,
) -> R<(Value, FlangerReport)> {
    refuse_traversal(source, "source")?;
    refuse_traversal(output, "output")?;
    if output.exists() && !request.overwrite {
        return Err(format!(
            "the output must be a new path: {} already exists; name another output or set `overwrite`",
            output.display()
        ));
    }
    let _budget = request_budget(request);
    let mut delivery = audio_io::read_media(source)?;
    if delivery.audio.is_empty() {
        return Err(format!(
            "{} carries no decodable audio track",
            source.display()
        ));
    }

    let format = AudioFormat::resolve_output(output, request.format.as_deref())?;
    let carries_video = delivery.has_video();
    if carries_video && !format.supports_video() {
        return Err(format!(
            "{} carries video, which a .{} delivery cannot hold; name an mp4, mkv or mov output",
            source.display(),
            format.extension()
        ));
    }

    if let Some(index) = request.track {
        if index >= delivery.audio.len() {
            return Err(format!(
                "{} carries {} audio tracks, so track {index} does not exist",
                source.display(),
                delivery.audio.len()
            ));
        }
        delivery.audio.swap(0, index);
        delivery.audio.truncate(1);
    }

    let _audio_lease = reserve_audio(policy, &delivery.audio)?;
    let mut first_report = None;
    for track in &mut delivery.audio {
        if request.downmix {
            fold_to_stereo(track);
        }
        let (flanged, report) = apply_with_policy(track, &request.config, policy, workers)?;
        *track = flanged;
        first_report.get_or_insert(report);
    }

    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create the output directory: {error}"))?;
        }
    }

    if request.strip_metadata {
        for track in delivery.audio.iter_mut() {
            track.name = String::new();
            track.language = *b"und";
        }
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
            staging.set_file_name(format!(".{stem}.flanger-staging"));
        } else {
            staging.set_file_name(format!(".{stem}.flanger-staging.{extension}"));
        }
        Some(staging)
    } else {
        None
    };
    let destination = staging.as_deref().unwrap_or(output);
    let receipt = match audio_io::write_media(
        destination,
        &delivery,
        request.format.as_deref(),
        request.bitrate_kbps,
    ) {
        Ok(receipt) => receipt,
        Err(error) => {
            if let Some(staging) = &staging {
                let _ = std::fs::remove_file(staging);
            }
            return Err(error);
        }
    };
    if let Some(staging) = &staging {
        if let Err(error) = std::fs::rename(staging, output) {
            let _ = std::fs::remove_file(staging);
            return Err(format!(
                "Cannot move the finished delivery into {}: {error}",
                output.display()
            ));
        }
    }

    let bytes = delivery_bytes(output)?;
    let mut report = first_report.ok_or_else(|| "the flanger produced no report".to_string())?;
    report.video_preserved = carries_video && receipt.video_preserved;
    let document = json!({
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "bytes": bytes,
        "format": receipt.format.extension(),
        "tracks": delivery.audio.len(),
        "report": report.to_json(),
    });
    Ok((document, report))
}

/// Flanger every source the request names.
///
/// The effective worker budget is partitioned across files and per-file
/// channels so both multi-file batches and single multichannel files use
/// multiple CPU cores without oversubscription, and results assemble in
/// deterministic source order.
fn run_batch(request: &Request, policy: &BudgetPolicy) -> R<(Vec<(Value, FlangerReport)>, usize)> {
    let total = request.sources.len();
    let total_workers = effective_workers(request.workers, policy);
    // The requested workers are honoured: the batch runs one worker per file
    // and each file takes a share of what is left, so every file runs at
    // least one worker and no worker is invented.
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
                policy,
                per_file_workers,
            )?);
        }
        let used = out
            .iter()
            .map(|(_, report)| report.workers)
            .max()
            .unwrap_or(0);
        return Ok((out, used));
    }

    let next = std::sync::atomic::AtomicUsize::new(0);
    let batches: Vec<Vec<(usize, R<(Value, FlangerReport)>)>> = std::thread::scope(|scope| {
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
                            process_source(source, &output, request, policy, per_file_workers)
                        });
                        mine.push((index, outcome));
                    }
                    mine
                })
            })
            .collect();
        join_workers(handles)
    })?;

    let mut results: Vec<Option<R<(Value, FlangerReport)>>> = vec![None; total];
    let mut used = 0;
    for batch in batches {
        let mut widest = 0;
        for (index, outcome) in batch {
            if let Ok((_, report)) = &outcome {
                widest = widest.max(report.workers);
            }
            results[index] = Some(outcome);
        }
        used += widest;
    }
    let mut out = Vec::with_capacity(total);
    for (index, result) in results.into_iter().enumerate() {
        match result {
            Some(Ok(value)) => out.push(value),
            Some(Err(error)) => {
                return Err(format!("{}: {error}", request.sources[index].display()))
            }
            None => return Err("a flanger worker produced no result".to_string()),
        }
    }
    Ok((out, used))
}

/// Play every source the request names through the live preview.
///
/// The programme streams to the sound card as it is read, so the listener
/// hears the flanger while the file is still being decoded.
fn run_monitor(request: &Request, policy: &BudgetPolicy) -> R<(Vec<Value>, usize)> {
    let mut documents = Vec::with_capacity(request.sources.len());
    let mut workers = 0;
    for source in &request.sources {
        let report = monitor_source(source, request, policy)?;
        // Sources play sequentially, so report the widest completed block.
        workers = workers.max(report.workers);
        documents.push(json!({
            "source": source.display().to_string(),
            "report": report.to_json(),
        }));
    }
    Ok((documents, workers))
}

/// Stream one source through the live preview and out to the sound card.
fn monitor_source(source: &Path, request: &Request, policy: &BudgetPolicy) -> R<MonitorReport> {
    refuse_traversal(source, "source")?;
    let _budget = request_budget(request);
    let audio = audio_io::read_media(source)?.audio;
    if audio.is_empty() {
        return Err(format!(
            "{} carries no decodable audio track",
            source.display()
        ));
    }
    let index = request.track.unwrap_or(0);
    let tracks = audio.len();
    let mut track = audio.into_iter().nth(index).ok_or_else(|| {
        format!(
            "{} carries {} audio tracks, so track {index} does not exist",
            source.display(),
            tracks
        )
    })?;
    let _audio_lease = reserve_audio(policy, std::slice::from_ref(&track))?;
    if request.downmix {
        fold_to_stereo(&mut track);
    }
    // A programme carries at least one channel, so the preview never divides
    // by a channel count of zero.
    let channels = track.channels.max(1);

    let mut monitor = FlangerMonitor::new_with_policy(
        track.sample_rate,
        channels,
        &request.config,
        request.hardware,
        policy,
        request.workers,
    )?;
    let frames = track.frames();
    let mut block = try_vec_zeroed(MONITOR_CHUNK_FRAMES * channels, "live flanger input")?;
    let mut position = 0usize;
    let mut panel_checked_at = 0u64;
    while position < frames {
        let count = MONITOR_CHUNK_FRAMES.min(frames - position);
        let input = &track.samples[position * channels..(position + count) * channels];
        for (sample, &dry) in block.iter_mut().zip(input) {
            *sample = f64::from(dry);
        }
        monitor.push(&mut block[..input.len()])?;
        position += count;
        // The figures are read from the settings panel between blocks, so a
        // figure changed while the programme plays takes effect at once.
        let played = position as u64;
        if played.saturating_sub(panel_checked_at) >= u64::from(track.sample_rate) {
            panel_checked_at = played;
            if let Some(config) = panel_config(monitor.config(), &monitor.owned) {
                if config != *monitor.config() {
                    monitor.apply(&config)?;
                }
            }
        }
    }
    monitor.finish()
}

/// Run the flanger operation over the sources the request names.
pub fn operation(input: &Value) -> R<Value> {
    let request = request_of(input)?;
    let policy = resolve_resource_policy(request.resource_mode);

    if request.action == Action::Monitor {
        let (documents, workers) = run_monitor(&request, &policy)?;
        let summary = json!({
            "processed": documents.len(),
            "action": request.action.name(),
            "resource_mode": policy.mode.key(),
            "workers": workers,
            "files": documents,
        });
        if let Some(path) = &request.report {
            write_report(path, &summary)?;
        }
        return Ok(summary);
    }

    let (documents, workers) = run_batch(&request, &policy)?;
    let summary = json!({
        "processed": documents.len(),
        "action": request.action.name(),
        "resource_mode": policy.mode.key(),
        "workers": workers,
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
            return Err(format!("Unknown flanger_effect field {key:?}"));
        }
        if value.is_null() {
            return Err(format!("The flanger_effect field {key:?} carries null"));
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

    #[test]
    fn missing_delivery_metadata_returns_the_file_error() {
        let output =
            std::env::temp_dir().join(format!("missing-flanger-{}.wav", std::process::id()));
        let cause = output.metadata().unwrap_err();
        let error = delivery_bytes(&output).unwrap_err();
        assert!(error.contains(&output.display().to_string()), "{error}");
        assert!(error.contains(&cause.to_string()), "{error}");
    }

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
    fn the_delay_line_returns_the_sample_it_holds() {
        let mut comb = Comb::new(64).unwrap();
        comb.process(1.0, 4.0, 0.0);
        comb.process(2.0, 4.0, 0.0);
        comb.process(3.0, 4.0, 0.0);
        comb.process(4.0, 4.0, 0.0);
        // The fourth frame back holds the first sample.
        assert!((comb.read(4.0) - 1.0).abs() < 1e-12);
        assert!((comb.read(2.0) - 3.0).abs() < 1e-12);
    }

    #[test]
    fn the_delay_line_reads_between_frames() {
        let mut comb = Comb::new(64).unwrap();
        comb.process(0.0, 4.0, 0.0);
        comb.process(10.0, 4.0, 0.0);
        comb.process(20.0, 4.0, 0.0);
        // Halfway between the second and the third sample.
        assert!((comb.read(1.5) - 15.0).abs() < 1e-12);
    }

    #[test]
    fn the_feedback_returns_the_delay_into_the_line() {
        let mut comb = Comb::new(64).unwrap();
        let coefficient = feedback_coefficient(0.5);
        // The line starts empty, so the first two frames return silence.
        assert!((comb.process(1.0, 2.0, 0.5) - 0.0).abs() < 1e-12);
        assert!((comb.process(0.0, 2.0, 0.5) - 0.0).abs() < 1e-12);
        // The third frame reads the first sample back.
        assert!((comb.process(0.0, 2.0, 0.5) - 1.0).abs() < 1e-12);
        // The feedback rides on what the comb pushes, so the ringing arrives
        // one delay later: the fifth frame reads the second sample, which
        // carries the stable coefficient of the first.
        assert!((comb.process(0.0, 2.0, 0.5) - 0.0).abs() < 1e-12);
        assert!((comb.process(0.0, 2.0, 0.5) - coefficient).abs() < 1e-12);
    }

    #[test]
    fn feedback_stays_finite_for_unbounded_finite_requests() {
        let coefficient = feedback_coefficient(f64::MAX);
        assert!(coefficient.is_finite());
        assert!((0.0..1.0).contains(&coefficient));
        assert!((1.0 / (1.0 - coefficient)).is_finite());

        let mut comb = Comb::new(1).unwrap();
        for _ in 0..10_000 {
            let wet = comb.process(0.5, 1.0, f64::MAX);
            assert!(wet.is_finite());
            assert!(comb.line.iter().all(|sample| sample.is_finite()));
        }
    }

    #[test]
    fn unbounded_rate_and_smoothing_keep_their_runtime_math_finite() {
        let request = request_of(&json!({
            "source": "probe.wav",
            "rate_hz": f64::MAX,
            "feedback": f64::MAX,
            "smoothing_ms": f64::MAX,
        }))
        .unwrap();
        assert_eq!(request.config.rate_hz, f64::MAX);
        assert_eq!(request.config.feedback, f64::MAX);
        assert_eq!(request.config.smoothing_ms, f64::MAX);
        assert_eq!(
            smoothing_coefficient(48_000, request.config.smoothing_ms),
            0.0
        );

        let advance = phase_step(request.config.rate_hz, 48_000);
        assert!(advance.is_finite());
        assert!((0.0..=1.0).contains(&advance));
        let mut phase = 0.75;
        for _ in 0..10_000 {
            phase = (phase + advance).rem_euclid(1.0);
            assert!(phase.is_finite());
            assert!((0.0..1.0).contains(&phase));
        }
    }

    #[test]
    fn the_comb_delays_the_programme_without_feedback() {
        let mut comb = Comb::new(64).unwrap();
        assert!((comb.process(1.0, 4.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((comb.process(2.0, 4.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((comb.process(3.0, 4.0, 0.0) - 0.0).abs() < 1e-12);
        assert!((comb.process(4.0, 4.0, 0.0) - 0.0).abs() < 1e-12);
        // The first sample comes back four frames later.
        assert!((comb.process(5.0, 4.0, 0.0) - 1.0).abs() < 1e-12);
        assert!((comb.process(6.0, 4.0, 0.0) - 2.0).abs() < 1e-12);
    }

    #[test]
    fn the_sine_and_the_triangle_both_run_from_minus_one_to_one() {
        for step in 0..100 {
            let phase = step as f64 / 100.0;
            let sine = Waveform::Sine.value(phase);
            let triangle = Waveform::Triangle.value(phase);
            assert!((-1.0 - 1e-9..=1.0 + 1e-9).contains(&sine));
            assert!((-1.0 - 1e-9..=1.0 + 1e-9).contains(&triangle));
        }
        assert!((Waveform::Sine.value(0.25) - 1.0).abs() < 1e-9);
        assert!((Waveform::Triangle.value(0.5) - 1.0).abs() < 1e-9);
        assert!((Waveform::Triangle.value(0.0) + 1.0).abs() < 1e-9);
    }

    #[test]
    fn a_dry_mix_leaves_the_programme_alone() {
        let track = tone(0.2, 48_000, 2, 440.0);
        let config = FlangerConfig {
            mix: 0.0,
            output_gain_db: 0.0,
            peak_ceiling_db: 0.0,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (flanged, report) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        assert_eq!(flanged.samples.len(), track.samples.len());
        assert_eq!(report.output_frames, report.input_frames);
        for (before, after) in track.samples.iter().zip(flanged.samples.iter()) {
            assert!((*before - *after).abs() < 1e-6);
        }
    }

    #[test]
    fn a_full_mix_changes_the_programme() {
        let track = tone(0.2, 48_000, 2, 440.0);
        let config = FlangerConfig {
            mix: 1.0,
            feedback: 0.7,
            depth_ms: 4.0,
            peak_ceiling_db: 0.0,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (flanged, report) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        assert_eq!(flanged.samples.len(), track.samples.len());
        let changed = track
            .samples
            .iter()
            .zip(flanged.samples.iter())
            .filter(|(before, after)| (*before - *after).abs() > 1e-4)
            .count();
        assert!(changed > 0, "the flanger left the programme untouched");
        assert!(report.wet_peak_dbfs > -96.0);
    }

    #[test]
    fn the_render_keeps_the_frame_count() {
        let track = tone(0.5, 48_000, 2, 220.0);
        let config = FlangerConfig::default();
        let policy = resolve_resource_policy(None);
        let (flanged, report) = apply_with_policy(&track, &config, &policy, 4).unwrap();
        assert_eq!(report.input_frames, report.output_frames);
        assert_eq!(flanged.frames(), track.frames());
    }

    #[test]
    fn the_render_is_the_same_on_every_core_count() {
        let track = tone(0.4, 48_000, 2, 330.0);
        let config = FlangerConfig::default();
        let policy = resolve_resource_policy(None);
        let (one, _) = apply_with_policy(&track, &config, &policy, 1).unwrap();
        let (many, _) = apply_with_policy(&track, &config, &policy, 8).unwrap();
        for (before, after) in one.samples.iter().zip(many.samples.iter()) {
            assert_eq!(before.to_bits(), after.to_bits());
        }
    }

    #[test]
    fn the_render_reserves_both_full_length_buffers_in_bounded_modes() {
        let config = FlangerConfig::default();
        let track = tone(0.5, 48_000, 2, 330.0);
        // Enough for the double-precision mix, but not its simultaneous delivery.
        let limit = track.samples.len() * size_of::<f64>() + 32_768;
        for mode in [
            ResourceMode::Standard,
            ResourceMode::Performance,
            ResourceMode::Yolo,
        ] {
            let mut policy = resolve_resource_policy(Some(mode));
            policy.ceiling = crate::memory_budget::Ceiling::Bytes(limit as u64);
            let result = apply_with_policy(&track, &config, &policy, 2);
            if mode.is_yolo() {
                assert_eq!(result.unwrap().0.frames(), track.frames());
            } else {
                let error = result.unwrap_err();
                assert!(
                    error.contains("offline flanger render") && error.contains(mode.key()),
                    "{error}"
                );
            }
        }
    }

    #[test]
    fn channel_workers_own_disjoint_planes_and_all_failures_are_joined() {
        let mut states = ChannelState::bank(48_000, &FlangerConfig::default(), 5).unwrap();
        let mut planes = vec![0.0; 5 * 7];
        let threads = std::sync::Mutex::new(std::collections::HashSet::new());
        let used = run_channels(&mut states, &mut planes, 3, |channel, _, out| {
            threads.lock().unwrap().insert(std::thread::current().id());
            out.fill((channel + 1) as f64);
        })
        .unwrap();
        assert_eq!(used, 3);
        assert_eq!(threads.into_inner().unwrap().len(), used);
        for (index, plane) in planes.chunks_exact(7).enumerate() {
            assert_eq!(plane, &[(index + 1) as f64; 7]);
        }

        // Two workers fail. An early return after the first join would let
        // the other panic escape the scope instead of refusing this render.
        let error = run_channels(&mut states, &mut planes, 3, |channel, _, out| {
            if channel == 0 || channel == 2 {
                panic!("channel processing failed");
            }
            out.fill(0.5);
        })
        .unwrap_err();
        assert!(error.contains("worker panicked"), "{error}");
        assert_eq!(&planes[4 * 7..], &[0.5; 7]);
    }

    #[test]
    fn monitor_workers_preserve_feedback_and_smoothing_across_partial_blocks() {
        let policy = resolve_resource_policy(None);
        let mut config = FlangerConfig::default();
        let mut serial =
            FlangerMonitor::new_with_policy(48_000, 5, &config, false, &policy, 1).unwrap();
        let mut parallel =
            FlangerMonitor::new_with_policy(48_000, 5, &config, false, &policy, 3).unwrap();
        assert_eq!(parallel.finish().unwrap().workers, 0);
        for frames in [701, MONITOR_CHUNK_FRAMES + 37, 61] {
            let mut input: Vec<_> = (0..frames * 5).map(|i| (i as f64 * 0.017).sin()).collect();
            let mut other = input.clone();
            serial.push(&mut input).unwrap();
            parallel.push(&mut other).unwrap();
            assert_eq!(input, other);
            config.rate_hz += 1.0;
            config.mix *= 0.5;
            serial.apply(&config).unwrap();
            parallel.apply(&config).unwrap();
        }
        let mut report = parallel.finish().unwrap();
        assert_eq!(report.workers, 3);
        report.workers = 1;
        assert_eq!(report.to_json(), serial.finish().unwrap().to_json());
    }

    #[test]
    fn stereo_folding_reuses_the_source_without_overwriting_unread_frames() {
        let mut track = Soundtrack::new(
            48_000,
            3,
            vec![0.25, 0.5, 0.75, -0.5, 0.0, -0.25, 1.0, 0.0, -1.0],
        );
        let source = track.samples.as_ptr();
        fold_to_stereo(&mut track);
        assert_eq!(track.channels, 2);
        assert_eq!(track.samples.as_ptr(), source);
        assert_eq!(track.samples, [0.5, 0.5, -0.25, -0.25, 0.0, 0.0]);
    }

    #[test]
    fn linked_channels_run_the_same_oscillator() {
        let track = tone(0.3, 48_000, 2, 440.0);
        let config = FlangerConfig {
            link_channels: true,
            mix: 1.0,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (flanged, _) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        for frame in 0..flanged.frames() {
            let left = flanged.samples[frame * 2];
            let right = flanged.samples[frame * 2 + 1];
            assert!((left - right).abs() < 1e-6, "the channels drifted apart");
        }
    }

    #[test]
    fn independent_channels_run_apart() {
        let track = tone(0.3, 48_000, 2, 440.0);
        let config = FlangerConfig {
            link_channels: false,
            stereo_spread: 1.0,
            mix: 1.0,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (flanged, _) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        let apart = (0..flanged.frames())
            .filter(|frame| {
                (flanged.samples[frame * 2] - flanged.samples[frame * 2 + 1]).abs() > 1e-5
            })
            .count();
        assert!(apart > 0, "the channels ran together");
    }

    #[test]
    fn the_peak_ceiling_holds_the_delivery() {
        let track = tone(0.2, 48_000, 2, 440.0);
        let config = FlangerConfig {
            mix: 1.0,
            feedback: 0.9,
            depth_ms: 6.0,
            peak_ceiling_db: -12.0,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (flanged, report) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        let ceiling = 10f64.powf(-12.0 / 20.0);
        let loudest = peak(&flanged.samples);
        assert!(
            loudest <= ceiling + 1e-4,
            "the delivery ran over the ceiling"
        );
        assert!(report.ceiling_trim_db < 0.0);
        assert_eq!(report.output_peak_dbfs, 20.0 * loudest.log10());
    }

    #[test]
    fn the_sweep_reaches_the_delay_the_caller_asked_for() {
        let track = tone(0.5, 48_000, 2, 440.0);
        let config = FlangerConfig {
            base_delay_ms: 2.0,
            depth_ms: 4.0,
            rate_hz: 4.0,
            mix: 1.0,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (_, report) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        assert!(report.min_delay_ms >= 1.9 && report.min_delay_ms <= 2.2);
        assert!(report.max_delay_ms >= 5.8 && report.max_delay_ms <= 6.2);
    }

    #[test]
    fn a_figure_moved_while_the_programme_plays_arrives_without_a_step() {
        let config = FlangerConfig {
            rate_hz: 1.0,
            smoothing_ms: 50.0,
            ..FlangerConfig::default()
        };
        let mut engine = FlangerEngine::new(48_000, 1, &config).unwrap();
        let mut block = vec![0.25f64; 4_800];
        engine.process_block(&mut block).unwrap();
        // The working figure stands at the request's figure while the request
        // holds.
        assert!((engine.current.rate_hz - 1.0).abs() < 1e-9);
        let moved = FlangerConfig {
            rate_hz: 8.0,
            ..config.clone()
        };
        engine.apply(&moved).unwrap();
        let mut after = vec![0.25f64; 4_800];
        engine.process_block(&mut after).unwrap();
        // The figure moves toward the request rather than jumping to it.
        assert!(engine.current.rate_hz > 1.0, "the figure did not move");
        assert!(engine.current.rate_hz < 8.0, "the figure arrived as a step");
        // And the programme shows no step either.
        let jump = (after[0] - after[1]).abs();
        assert!(jump < 0.01, "the programme arrived as a step");
    }

    /// The refusal a request earns, or a panic when it is accepted.
    fn request_error(input: &Value) -> String {
        match request_of(input) {
            Ok(_) => panic!("the request was accepted"),
            Err(error) => error,
        }
    }

    #[test]
    fn the_request_refuses_a_rate_below_zero() {
        let input = json!({
            "source": "probe.wav",
            "rate_hz": -0.5,
        });
        let error = request_error(&input);
        assert!(
            error.contains("rate_hz") && error.contains("minimum"),
            "{error}"
        );
    }

    #[test]
    fn the_request_reads_every_rate_the_oscillator_supports() {
        // The oscillator advances by the rate reduced into one turn of the
        // track's cycle, so every finite nonnegative rate is readable,
        // including the slow ones the engine used to refuse.
        for rate in [0.0, 0.001, 0.009_999, 0.01, 0.5, 48_000.0, 1.0e9] {
            let input = json!({
                "source": "probe.wav",
                "rate_hz": rate,
            });
            let request = request_of(&input).unwrap();
            assert_eq!(request.config.rate_hz, rate);
        }
    }

    #[test]
    fn the_request_reads_a_trim_over_the_whole_finite_range() {
        // The trim names no reference, so the whole finite range is readable,
        // and the ceiling is held to full scale and nothing below it.
        for gain in [-1_000.0, -120.0, -60.0, 0.0, 24.0, 60.0, 1_000.0] {
            let input = json!({
                "source": "probe.wav",
                "output_gain_db": gain,
            });
            let request = request_of(&input).unwrap();
            assert_eq!(request.config.output_gain_db, gain);
        }
        for ceiling in [-1_000.0, -120.0, -60.0, -1.0, 0.0] {
            let input = json!({
                "source": "probe.wav",
                "peak_ceiling_db": ceiling,
            });
            let request = request_of(&input).unwrap();
            assert_eq!(request.config.peak_ceiling_db, ceiling);
        }
        let error = request_error(&json!({
            "source": "probe.wav",
            "peak_ceiling_db": 0.5,
        }));
        assert!(
            error.contains("peak_ceiling_db") && error.contains("maximum"),
            "{error}"
        );
    }

    #[test]
    fn an_extreme_trim_leaves_the_delivery_finite() {
        let track = tone(0.5, 48_000, 2, 220.0);
        let config = FlangerConfig {
            output_gain_db: f64::MAX,
            ..FlangerConfig::default()
        };
        let policy = resolve_resource_policy(None);
        let (flanged, report) = apply_with_policy(&track, &config, &policy, 2).unwrap();
        assert!(
            flanged.samples.iter().all(|sample| sample.is_finite()),
            "the saturated trim left a sample that is not a number"
        );
        assert!(report.ceiling_trim_db.is_finite());
        assert!(report.output_peak_dbfs <= 0.0);
    }

    #[test]
    fn the_request_refuses_a_figure_it_does_not_read() {
        let input = json!({
            "source": "probe.wav",
            "reverb_gain_db": 3.0,
        });
        let error = request_error(&input);
        assert!(error.contains("reverb_gain_db"), "{error}");
    }

    #[test]
    fn the_request_refuses_an_unknown_waveform() {
        let input = json!({
            "source": "probe.wav",
            "waveform": "square",
        });
        let error = request_error(&input);
        assert!(error.contains("waveform"), "{error}");
    }

    #[test]
    fn the_request_reads_every_figure() {
        let input = json!({
            "source": "probe.wav",
            "rate_hz": 0.25,
            "depth_ms": 5.0,
            "base_delay_ms": 2.0,
            "feedback": 0.4,
            "mix": 0.3,
            "waveform": "triangle",
            "phase": 0.25,
            "link_channels": true,
            "stereo_spread": 0.75,
            "output_gain_db": -3.0,
            "peak_ceiling_db": -2.0,
            "smoothing_ms": 40.0,
        });
        let request = request_of(&input).unwrap();
        assert_eq!(request.config.rate_hz, 0.25);
        assert_eq!(request.config.depth_ms, 5.0);
        assert_eq!(request.config.base_delay_ms, 2.0);
        assert_eq!(request.config.feedback, 0.4);
        assert_eq!(request.config.mix, 0.3);
        assert_eq!(request.config.waveform, Waveform::Triangle);
        assert_eq!(request.config.phase, 0.25);
        assert!(request.config.link_channels);
        assert_eq!(request.config.stereo_spread, 0.75);
        assert_eq!(request.config.output_gain_db, -3.0);
        assert_eq!(request.config.peak_ceiling_db, -2.0);
        assert_eq!(request.config.smoothing_ms, 40.0);
    }

    #[test]
    fn the_saved_defaults_are_checked_against_the_engine() {
        let mut values = Map::new();
        values.insert("rate_hz".into(), json!(0.5));
        values.insert("waveform".into(), json!("sine"));
        assert!(validate_defaults(&values).is_ok());

        let mut high = Map::new();
        high.insert("rate_hz".into(), json!(900.0));
        high.insert("feedback".into(), json!(4.0));
        high.insert("smoothing_ms".into(), json!(1_500.0));
        assert!(validate_defaults(&high).is_ok());

        let mut bad = Map::new();
        bad.insert("rate_hz".into(), json!(-0.5));
        let error = validate_defaults(&bad).expect_err("a negative rate is refused");
        assert!(error.contains("rate_hz"), "{error}");

        // Zero hertz is the floor of a rate, so a saved document may hold it:
        // the oscillator then holds its sweep.
        let mut slow = Map::new();
        slow.insert("rate_hz".into(), json!(0.0));
        assert!(validate_defaults(&slow).is_ok());

        let mut unknown = Map::new();
        unknown.insert("room".into(), json!("hall"));
        assert!(validate_defaults(&unknown).is_err());
    }

    #[test]
    fn comb_growth_preserves_history_across_all_write_positions() {
        for initial_writes in [8usize, 11, 16, 21] {
            let mut comb = Comb::new(5).unwrap();
            let old_len = comb.line.len();
            assert_eq!(old_len, 8);
            for step in 1..=initial_writes {
                comb.process(step as f64, 2.0, 0.0);
            }
            // Capture every readable delay before growth.
            let before: Vec<f64> = (1..=(old_len - 2))
                .map(|delay| comb.read(delay as f64))
                .collect();

            let new_len = 24usize;
            comb.install_grown_line(try_vec_zeroed(new_len, "test grown line").unwrap());
            assert_eq!(comb.line.len(), new_len);
            // Every existing delay must return the exact same historical sample.
            for (offset, expected) in before.iter().enumerate() {
                let delay = (offset + 1) as f64;
                assert!(
                    (comb.read(delay) - expected).abs() < 1e-12,
                    "initial_writes={initial_writes} delay={delay}"
                );
            }
            // Older delays beyond the previous buffer length read silence.
            for delay in (old_len + 1)..=(new_len - 2) {
                assert_eq!(comb.read(delay as f64), 0.0);
            }
            // Pushing a new sample advances the history seamlessly.
            comb.process(999.0, 2.0, 0.0);
            assert!((comb.read(1.0) - 999.0).abs() < 1e-12);
            assert!((comb.read(2.0) - before[0]).abs() < 1e-12);
            assert!((comb.read((old_len - 1) as f64) - before[old_len - 3]).abs() < 1e-12);
        }
    }

    #[test]
    fn live_apply_switches_waveform_and_grows_delay_line_without_ceiling() {
        let initial = FlangerConfig {
            waveform: Waveform::Sine,
            base_delay_ms: 1.0,
            depth_ms: 3.0,
            rate_hz: 2.0,
            feedback: 0.0,
            mix: 1.0,
            smoothing_ms: 0.0,
            ..FlangerConfig::default()
        };
        let mut switched = FlangerEngine::new(48_000, 1, &initial).unwrap();
        let mut control = FlangerEngine::new(48_000, 1, &initial).unwrap();
        let initial_len = switched.delay_line_len();
        assert_eq!(
            initial_len,
            Comb::length(max_delay_frames(48_000, &initial).unwrap()).unwrap()
        );

        // Advance past frame 0 so both engines have live state.
        let mut warmup = vec![0.25f64; 1_000];
        let mut warmup_control = warmup.clone();
        switched.process_block(&mut warmup).unwrap();
        control.process_block(&mut warmup_control).unwrap();
        assert_eq!(warmup, warmup_control);

        // Switch waveform from Sine to Triangle only and confirm output diverges.
        let triangle_only = FlangerConfig {
            waveform: Waveform::Triangle,
            ..initial.clone()
        };
        switched.apply(&triangle_only).unwrap();
        let mut block_switched: Vec<f64> = (0..4_800).map(|i| (i as f64 * 0.07).sin()).collect();
        let mut block_control = block_switched.clone();
        switched.process_block(&mut block_switched).unwrap();
        control.process_block(&mut block_control).unwrap();
        assert_eq!(switched.current.waveform, Waveform::Triangle);
        let max_diff = block_switched
            .iter()
            .zip(&block_control)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, f64::max);
        assert!(
            max_diff > 1e-3,
            "switching waveform via apply must change oscillator output (diff={max_diff})"
        );

        // Grow delay far past the old 50 ms / 20 ms ceilings: 120 ms base + 0 ms depth = 5,760 frames.
        let large_delay = FlangerConfig {
            waveform: Waveform::Triangle,
            base_delay_ms: 120.0,
            depth_ms: 0.0,
            feedback: 0.0,
            mix: 1.0,
            smoothing_ms: 0.0,
            ..initial
        };
        switched.apply(&large_delay).unwrap();
        assert!(switched.delay_line_len() >= 5_760 + 3);

        // Flush existing history with silence, then inject a unit impulse and verify it arrives at 5,760 frames.
        let mut flush = vec![0.0f64; 6_000];
        switched.process_block(&mut flush).unwrap();
        let mut impulse = vec![0.0f64; 6_000];
        impulse[0] = 1.0;
        switched.process_block(&mut impulse).unwrap();
        let peak_index = impulse
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
            .map(|(idx, _)| idx)
            .unwrap();
        assert_eq!(
            peak_index, 5_760,
            "impulse must emerge at 120 ms (5760 frames)"
        );
        assert!((impulse[5_760] - 1.0).abs() < 1e-12);
        let (_, max_ms) = switched.delay_span_ms();
        assert!(
            (max_ms - 120.0).abs() < 1e-9,
            "reported max_delay_ms={max_ms}"
        );
    }

    #[test]
    fn live_monitor_apply_resizes_budget_lease_and_honors_yolo() {
        let small = FlangerConfig {
            base_delay_ms: 1.0,
            depth_ms: 3.0,
            ..FlangerConfig::default()
        };
        let medium = FlangerConfig {
            base_delay_ms: 250.0,
            depth_ms: 100.0,
            ..FlangerConfig::default()
        };
        // 100 s @ 48 kHz * 2 ch * 8 bytes ~ 76.8 MB, well above the 16 MB tight ceiling.
        let huge = FlangerConfig {
            base_delay_ms: 100_000.0,
            depth_ms: 0.0,
            ..FlangerConfig::default()
        };

        // Bounded Standard policy: small fits even alongside parallel tests, huge exceeds 16 MB.
        let mut tight = resolve_resource_policy(Some(ResourceMode::Standard));
        tight.ceiling = crate::memory_budget::Ceiling::Bytes(16 * 1024 * 1024);
        let mut monitor =
            FlangerMonitor::new_with_policy(48_000, 2, &small, false, &tight, 2).unwrap();
        let before_bytes = monitor.lease.as_ref().unwrap().host_bytes();
        let error = monitor.apply(&huge).unwrap_err();
        assert!(
            error.contains("live flanger preview") && error.contains("standard"),
            "{error}"
        );
        assert_eq!(monitor.config(), &small);
        assert_eq!(monitor.lease.as_ref().unwrap().host_bytes(), before_bytes);

        // With room in Standard mode, apply grows the delay line beyond old ceilings and updates the lease.
        let mut roomy = resolve_resource_policy(Some(ResourceMode::Standard));
        roomy.ceiling = crate::memory_budget::Ceiling::Bytes(64 * 1024 * 1024);
        let mut monitor =
            FlangerMonitor::new_with_policy(48_000, 2, &small, false, &roomy, 2).unwrap();
        let before_bytes = monitor.lease.as_ref().unwrap().host_bytes();
        monitor.apply(&medium).unwrap();
        let after_bytes = monitor.lease.as_ref().unwrap().host_bytes();
        assert!(
            after_bytes > before_bytes,
            "{before_bytes} -> {after_bytes}"
        );
        assert_eq!(monitor.config(), &medium);

        // YOLO lifts the software budget ceiling so large delay growth succeeds even with a tight ceiling.
        let mut yolo = resolve_resource_policy(Some(ResourceMode::Yolo));
        yolo.ceiling = crate::memory_budget::Ceiling::Bytes(500_000);
        let mut monitor =
            FlangerMonitor::new_with_policy(48_000, 2, &small, false, &yolo, 2).unwrap();
        monitor.apply(&medium).unwrap();
        assert_eq!(monitor.config(), &medium);
    }

    #[test]
    fn offline_wet_peak_reports_true_comb_wet_signal_matching_monitor() {
        let mut samples = vec![0.0f32; 4_800];
        // The sweep reaches 5 ms (240 frames) at frame 2,400.
        // Only the 0.25 impulse exits the comb before the track ends; the 0.5 impulse stays dry-only.
        samples[2_400 - 240] = 0.25;
        samples[4_799] = 0.5;
        let track = Soundtrack::new(48_000, 1, samples.clone());
        let policy = resolve_resource_policy(None);

        for mix in [0.0, 0.25] {
            let config = FlangerConfig {
                waveform: Waveform::Triangle,
                rate_hz: 10.0,
                base_delay_ms: 1.0,
                depth_ms: 4.0,
                feedback: 0.0,
                mix,
                output_gain_db: 0.0,
                peak_ceiling_db: 0.0,
                ..FlangerConfig::default()
            };
            let (_, offline) = apply_with_policy(&track, &config, &policy, 1).unwrap();
            let mut monitor =
                FlangerMonitor::new_with_policy(48_000, 1, &config, false, &policy, 1).unwrap();
            let mut block: Vec<f64> = samples.iter().map(|&s| f64::from(s)).collect();
            monitor.push(&mut block).unwrap();
            let live = monitor.finish().unwrap();

            let expected_wet_db = 20.0 * 0.25f64.log10();
            assert!(
                (offline.wet_peak_dbfs - expected_wet_db).abs() < 1e-6,
                "mix={mix} offline wet_peak_dbfs={} expected={expected_wet_db}",
                offline.wet_peak_dbfs
            );
            assert!(
                (offline.wet_peak_dbfs - live.wet_peak_dbfs).abs() < 1e-6,
                "mix={mix} offline={} vs monitor={}",
                offline.wet_peak_dbfs,
                live.wet_peak_dbfs
            );
            assert!(
                (offline.input_peak_dbfs - 20.0 * 0.5f64.log10()).abs() < 1e-6,
                "input_peak_dbfs={}",
                offline.input_peak_dbfs
            );
        }
    }

    #[test]
    fn multi_source_monitor_does_not_require_output_directory() {
        let monitor = request_of(&json!({
            "action": "monitor",
            "hardware": false,
            "sources": ["first.wav", "second.wav"],
        }))
        .unwrap();
        assert_eq!(monitor.action, Action::Monitor);
        assert_eq!(monitor.sources.len(), 2);
        assert!(monitor.output.is_none());
        assert!(monitor.output_directory.is_none());

        let render_error = request_error(&json!({
            "action": "render",
            "sources": ["first.wav", "second.wav"],
        }));
        assert!(render_error.contains("output_directory"), "{render_error}");
    }

    #[test]
    fn delay_parameters_accept_unbounded_values_and_refuse_negatives() {
        let request = request_of(&json!({
            "source": "probe.wav",
            "base_delay_ms": 500.0,
            "depth_ms": 250.0,
        }))
        .unwrap();
        assert_eq!(request.config.base_delay_ms, 500.0);
        assert_eq!(request.config.depth_ms, 250.0);

        let mut defaults = Map::new();
        defaults.insert("base_delay_ms".into(), json!(150.0));
        defaults.insert("depth_ms".into(), json!(80.0));
        assert!(validate_defaults(&defaults).is_ok());

        let neg_base = request_error(&json!({"source": "probe.wav", "base_delay_ms": -0.5}));
        assert!(neg_base.contains("base_delay_ms"), "{neg_base}");
        let neg_depth = request_error(&json!({"source": "probe.wav", "depth_ms": -1.0}));
        assert!(neg_depth.contains("depth_ms"), "{neg_depth}");
    }

    #[test]
    fn explicit_worker_count_is_honored_without_cpu_core_clamping() {
        let policy = resolve_resource_policy(Some(ResourceMode::Standard));
        assert_eq!(effective_workers(64, &policy), 64);
        assert_eq!(effective_workers(1, &policy), 1);
        assert_eq!(
            effective_workers(0, &policy),
            policy.runtime_limits().parallel_encodes.max(1)
        );
    }
}
