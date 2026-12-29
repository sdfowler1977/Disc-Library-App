//! Broadcast sidechain ducking and per-source audio routing.
//!
//! A voice source (a microphone, a commentary track) drives a sidechain
//! detector that automatically lowers music and desktop sources while the
//! voice is active. Threshold, ratio, duck amount, attack, release and hold
//! are pure numbers the settings registry validates, and the same detector
//! runs block by block inside the live capture mixer, so what the stream
//! hears and what the recorder keeps come from one signal chain.
//!
//! The routing matrix sends every source to a configured recording output
//! track (defaulting to 6 tracks and configurable at runtime without a fixed
//! ceiling) and to the monitoring bus. Mixed sample rates and channel layouts
//! are conformed via windowed-sinc resampling and channel-matrix remixing,
//! independent ducked sources and output tracks execute in parallel across
//! bounded CPU workers with deterministic ordering, and no sample is ever
//! dropped. A source shorter than the program is zero-padded on its own track
//! rather than truncated, a muted source still occupies its frames, and an
//! invalid request is refused with a message naming the field instead of
//! being silently repaired.

use serde_json::{json, Value};
use std::thread;

/// Default number of recording output tracks when none is configured.
/// Callers may configure any positive track count at runtime.
pub const DEFAULT_OUTPUT_TRACKS: usize = 6;

/// Default ducking threshold: the key (voice) level in dBFS at which ducking begins.
pub const DEFAULT_THRESHOLD_DB: f64 = -24.0;
/// Default ducking ratio: how many dB of reduction one dB above the threshold commands.
pub const DEFAULT_RATIO: f64 = 4.0;
/// Default deepest duck in dB: the largest reduction the ratio may command.
pub const DEFAULT_AMOUNT_DB: f64 = 18.0;
/// Default attack in milliseconds: how fast the duck closes when the voice starts.
pub const DEFAULT_ATTACK_MS: f64 = 10.0;
/// Default release in milliseconds: how fast the duck reopens when the voice stops.
pub const DEFAULT_RELEASE_MS: f64 = 250.0;
/// Default hold in milliseconds: how long the duck stays closed after the voice stops.
pub const DEFAULT_HOLD_MS: f64 = 120.0;

/// The loudest threshold the registry accepts (dBFS).
pub const THRESHOLD_MIN_DB: f64 = -70.0;
/// The quietest threshold the registry accepts (dBFS).
pub const THRESHOLD_MAX_DB: f64 = 0.0;
/// The gentlest ducking ratio (1.0 commands no reduction at all).
pub const RATIO_MIN: f64 = 1.0;
/// The hardest ducking ratio the registry accepts.
pub const RATIO_MAX: f64 = 20.0;
/// The shallowest deepest-duck setting (dB).
pub const AMOUNT_MIN_DB: f64 = 0.0;
/// The deepest duck the registry accepts (dB).
pub const AMOUNT_MAX_DB: f64 = 40.0;
/// The longest attack the registry accepts (ms).
pub const ATTACK_MAX_MS: f64 = 1000.0;
/// The longest release the registry accepts (ms).
pub const RELEASE_MAX_MS: f64 = 5000.0;
/// The longest hold the registry accepts (ms).
pub const HOLD_MAX_MS: f64 = 5000.0;
/// The largest per-source gain or cut (dB) the routing matrix accepts.
pub const GAIN_MAX_DB: f64 = 24.0;

/// The flat request fields a saved `audio_ducking` operation document may carry.
pub const SAVED_DEFAULT_FIELDS: &[&str] = &[
    "threshold_db",
    "ratio",
    "amount_db",
    "attack_ms",
    "release_ms",
    "hold_ms",
    "max_output_tracks",
];

/// The validated ducking controls. Every field is a finite number inside the
/// registry bounds; [`DuckSettings::from_values`] refuses anything else.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DuckSettings {
    /// Key level (dBFS) at which ducking begins.
    pub threshold_db: f64,
    /// Reduction commanded per dB the key sits above the threshold.
    pub ratio: f64,
    /// Deepest duck the ratio may command (dB).
    pub amount_db: f64,
    /// Time the duck takes to close (ms).
    pub attack_ms: f64,
    /// Time the duck takes to reopen (ms).
    pub release_ms: f64,
    /// Time the duck stays closed after the key goes quiet (ms).
    pub hold_ms: f64,
    /// Number of supported recording output tracks (`>= 1`, runtime-configurable).
    pub max_output_tracks: usize,
}

impl Default for DuckSettings {
    fn default() -> Self {
        Self {
            threshold_db: DEFAULT_THRESHOLD_DB,
            ratio: DEFAULT_RATIO,
            amount_db: DEFAULT_AMOUNT_DB,
            attack_ms: DEFAULT_ATTACK_MS,
            release_ms: DEFAULT_RELEASE_MS,
            hold_ms: DEFAULT_HOLD_MS,
            max_output_tracks: DEFAULT_OUTPUT_TRACKS,
        }
    }
}

impl DuckSettings {
    /// Read the ducking and routing fields from a request object, defaulting
    /// each field the request omits, then validate the whole set.
    pub fn from_values(x: &Value) -> Result<Self, String> {
        let base = Self::default();
        let settings = Self {
            threshold_db: number_field(x, "threshold_db", base.threshold_db)?,
            ratio: number_field(x, "ratio", base.ratio)?,
            amount_db: number_field(x, "amount_db", base.amount_db)?,
            attack_ms: number_field(x, "attack_ms", base.attack_ms)?,
            release_ms: number_field(x, "release_ms", base.release_ms)?,
            hold_ms: number_field(x, "hold_ms", base.hold_ms)?,
            max_output_tracks: usize_field(x, "max_output_tracks", base.max_output_tracks)?,
        };
        settings.validate()?;
        Ok(settings)
    }

    /// Refuse any control outside the broadcast range the product documents.
    pub fn validate(&self) -> Result<(), String> {
        let finite = |name: &str, v: f64| {
            if v.is_finite() {
                Ok(())
            } else {
                Err(format!(
                    "Invalid audio_ducking {name}: expected a finite number"
                ))
            }
        };
        finite("threshold_db", self.threshold_db)?;
        finite("ratio", self.ratio)?;
        finite("amount_db", self.amount_db)?;
        finite("attack_ms", self.attack_ms)?;
        finite("release_ms", self.release_ms)?;
        finite("hold_ms", self.hold_ms)?;
        if !(THRESHOLD_MIN_DB..=THRESHOLD_MAX_DB).contains(&self.threshold_db) {
            return Err(format!(
                "Invalid audio_ducking threshold_db {}: must be between {THRESHOLD_MIN_DB} and {THRESHOLD_MAX_DB} dB",
                self.threshold_db
            ));
        }
        if !(RATIO_MIN..=RATIO_MAX).contains(&self.ratio) {
            return Err(format!(
                "Invalid audio_ducking ratio {}: must be between {RATIO_MIN} and {RATIO_MAX}",
                self.ratio
            ));
        }
        if !(AMOUNT_MIN_DB..=AMOUNT_MAX_DB).contains(&self.amount_db) {
            return Err(format!(
                "Invalid audio_ducking amount_db {}: must be between {AMOUNT_MIN_DB} and {AMOUNT_MAX_DB} dB",
                self.amount_db
            ));
        }
        if !(0.0 < self.attack_ms && self.attack_ms <= ATTACK_MAX_MS) {
            return Err(format!(
                "Invalid audio_ducking attack_ms {}: must be greater than 0 and at most {ATTACK_MAX_MS} ms",
                self.attack_ms
            ));
        }
        if !(0.0 < self.release_ms && self.release_ms <= RELEASE_MAX_MS) {
            return Err(format!(
                "Invalid audio_ducking release_ms {}: must be greater than 0 and at most {RELEASE_MAX_MS} ms",
                self.release_ms
            ));
        }
        if !(0.0 <= self.hold_ms && self.hold_ms <= HOLD_MAX_MS) {
            return Err(format!(
                "Invalid audio_ducking hold_ms {}: must be between 0 and {HOLD_MAX_MS} ms",
                self.hold_ms
            ));
        }
        if self.max_output_tracks == 0 {
            return Err("Invalid audio_ducking max_output_tracks 0: must be at least 1".into());
        }
        Ok(())
    }

    /// One-pole coefficients for the detector and the gain smoother. A zero
    /// time constant closes or opens instantly; the engine never divides by
    /// zero because attack and release are validated positive.
    fn coefficients(&self, sample_rate: u32) -> (f64, f64) {
        let dt = 1.0 / f64::from(sample_rate.max(1));
        let alpha = |seconds: f64| {
            if seconds <= 0.0 {
                1.0
            } else {
                1.0 - (-dt / seconds).exp()
            }
        };
        (
            alpha(self.attack_ms / 1000.0),
            alpha(self.release_ms / 1000.0),
        )
    }
}

fn number_field(x: &Value, key: &str, default: f64) -> Result<f64, String> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_f64()
            .ok_or_else(|| format!("Invalid audio_ducking {key}: expected a number")),
    }
}

fn usize_field(x: &Value, key: &str, default: usize) -> Result<usize, String> {
    match x.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(v) => v
            .as_u64()
            .and_then(|n| usize::try_from(n).ok())
            .ok_or_else(|| format!("Invalid audio_ducking {key}: expected a positive integer")),
    }
}

/// Which side of the sidechain a source plays.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    /// The voice: its level drives the ducking detector.
    Key,
    /// The music or desktop bed: its level is lowered by the detector.
    Ducked,
}

impl Role {
    /// Parse a request role value.
    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "key" => Ok(Role::Key),
            "ducked" => Ok(Role::Ducked),
            other => Err(format!(
                "Invalid audio_ducking source role {other:?}: expected key or ducked"
            )),
        }
    }

    /// The readable role name a report carries.
    pub fn as_str(self) -> &'static str {
        match self {
            Role::Key => "key",
            Role::Ducked => "ducked",
        }
    }
}

/// One row of the routing matrix: where a source is recorded and whether it
/// is also sent to monitoring.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SourceRoute {
    /// Index of the source in the input list.
    pub source: usize,
    /// Output track, `1..=max_output_tracks`.
    pub track: usize,
    /// Whether the source is also summed into the monitor mix.
    pub monitor: bool,
    /// Per-source gain in dB, negative for a cut.
    pub gain_db: f64,
    /// Whether the source is silenced on its track (its frames remain).
    pub mute: bool,
}

/// One source ready to route: interleaved samples plus its sidechain role.
pub struct SourceInput<'a> {
    /// Interleaved f32 samples, full scale 1.0.
    pub samples: &'a [f32],
    /// The sidechain role.
    pub role: Role,
    /// A readable label (the source path) the report echoes.
    pub label: String,
}

/// One source with its own native sample rate and channel count, ready to be
/// conformed by resampling and remixing before routing and ducking.
pub struct MixedSourceInput<'a> {
    /// Interleaved f32 samples, full scale 1.0.
    pub samples: &'a [f32],
    /// The source's native sample rate in Hz.
    pub sample_rate: u32,
    /// The source's native channel count.
    pub channels: usize,
    /// The sidechain role.
    pub role: Role,
    /// A readable label (the source path) the report echoes.
    pub label: String,
}

/// What became of one source after routing.
#[derive(Clone, Debug)]
pub struct SourceStats {
    /// Index of the source in the input list.
    pub index: usize,
    /// The readable source label.
    pub label: String,
    /// `"key"` or `"ducked"`.
    pub role: &'static str,
    /// The output track it was routed to.
    pub track: usize,
    /// Frames the source itself held.
    pub frames: usize,
    /// The per-source gain in dB applied.
    pub gain_db: f64,
    /// Whether the source was muted.
    pub muted: bool,
    /// Frames the sidechain ducked (shared across the ducked bus).
    pub ducked_frames: usize,
    /// The deepest reduction the duck applied, in dB (positive number).
    pub max_reduction_db: f64,
}

/// One recording output track and the sources summed into it.
#[derive(Clone, Debug)]
pub struct TrackPlan {
    /// The output track number, `1..=max_output_tracks`.
    pub track: usize,
    /// Indices of the sources routed to this track.
    pub sources: Vec<usize>,
}

/// The routed program: per-track buffers, the monitor mix, and the audit.
#[derive(Debug)]
pub struct RoutingOutput {
    /// The shared sample rate.
    pub sample_rate: u32,
    /// The shared channel count.
    pub channels: usize,
    /// Program length in frames: the longest source.
    pub frames: usize,
    /// Every output track in use, lowest track number first.
    pub tracks: Vec<TrackPlan>,
    /// Interleaved samples per track, parallel to [`RoutingOutput::tracks`].
    pub track_samples: Vec<Vec<f32>>,
    /// The monitoring mix, interleaved, zero when nothing monitors.
    pub monitor: Vec<f32>,
    /// One audit row per source.
    pub stats: Vec<SourceStats>,
}

impl RoutingOutput {
    /// The program mix: every routed track summed. Ducking and per-source
    /// gains are already inside the track buffers, so the program is a plain
    /// sum and never drops a routed source.
    pub fn program(&self) -> Vec<f32> {
        let mut program = vec![0.0_f32; self.frames * self.channels];
        for track in &self.track_samples {
            for (slot, sample) in program.iter_mut().zip(track.iter()) {
                *slot += *sample;
            }
        }
        program
    }
}

/// The live and offline sidechain ducking detector.
///
/// [`DuckEngine::advance`] runs the detector over one block of key samples
/// and records the per-frame gain the duck applies; [`DuckEngine::apply`]
/// scales any number of target buffers by that gain. The state persists
/// across calls, which is what makes the detector correct block by block in
/// the live capture path. [`DuckEngine::process`] is the combined form for a
/// single target.
pub struct DuckEngine {
    settings: DuckSettings,
    sample_rate: u32,
    attack_alpha: f64,
    release_alpha: f64,
    hold_frames: usize,
    hold_remaining: usize,
    envelope: f64,
    gain: f64,
    trace: Vec<f64>,
    ducked_frames: u64,
    frames: u64,
}

impl DuckEngine {
    /// Build a detector for one sample rate. The engine is silent-open until
    /// a loud key pushes it closed.
    pub fn new(settings: &DuckSettings, sample_rate: u32) -> Self {
        let (attack_alpha, release_alpha) = settings.coefficients(sample_rate);
        Self {
            settings: *settings,
            sample_rate: sample_rate.max(1),
            attack_alpha,
            release_alpha,
            hold_frames: ((settings.hold_ms / 1000.0) * f64::from(sample_rate.max(1))) as usize,
            hold_remaining: 0,
            envelope: 0.0,
            gain: 1.0,
            trace: Vec::new(),
            ducked_frames: 0,
            frames: 0,
        }
    }

    /// Run the detector over one block of interleaved key samples and record
    /// the per-frame gain for [`DuckEngine::apply`]. Call once per block,
    /// before applying the gain to any target.
    pub fn advance(&mut self, key: &[f32], channels: usize) {
        let channels = channels.max(1);
        let frames = key.len() / channels;
        self.trace.clear();
        self.trace.reserve(frames);
        let threshold = self.settings.threshold_db;
        let ratio = self.settings.ratio;
        let amount = self.settings.amount_db;
        let depth = 1.0 - 1.0 / ratio;
        for frame in 0..frames {
            let mut sum_sq = 0.0_f64;
            for channel in 0..channels {
                let s = f64::from(key[frame * channels + channel]);
                sum_sq += s * s;
            }
            let level = (sum_sq / channels as f64).sqrt().max(1e-9);
            self.envelope += self.attack_alpha * (level - self.envelope);
            let key_db = 20.0 * self.envelope.max(1e-9).log10();
            let (target_gain, held) = if key_db > threshold {
                let over = key_db - threshold;
                let reduction = (over * depth).min(amount).max(0.0);
                (10.0_f64.powf(-reduction / 20.0), true)
            } else if self.hold_remaining > 0 {
                self.hold_remaining -= 1;
                (self.gain, false)
            } else {
                (1.0, false)
            };
            if held {
                self.hold_remaining = self.hold_frames;
            }
            // The duck closes on the attack constant and reopens on the
            // release constant; hold freezes it wherever it stands.
            let alpha = if target_gain < self.gain {
                self.attack_alpha
            } else {
                self.release_alpha
            };
            self.gain += alpha * (target_gain - self.gain);
            self.gain = self.gain.clamp(0.0, 1.0);
            if self.gain < 1.0 - 1e-4 {
                self.ducked_frames += 1;
            }
            self.trace.push(self.gain);
        }
        self.frames += frames as u64;
    }

    /// Scale one interleaved target buffer by the gains recorded by the last
    /// [`DuckEngine::advance`]. Frames past the recorded block keep the last
    /// gain, so a target longer than its key is never left un-ducked.
    pub fn apply(&self, target: &mut [f32], channels: usize) {
        let channels = channels.max(1);
        let last = self.trace.last().copied().unwrap_or(1.0);
        let frames = target.len() / channels;
        for frame in 0..frames {
            let gain = self.trace.get(frame).copied().unwrap_or(last) as f32;
            for channel in 0..channels {
                target[frame * channels + channel] *= gain;
            }
        }
    }

    /// Advance the detector over `key` and apply the recorded gain to `target`
    /// in one call. Both buffers are interleaved with `channels` channels;
    /// the detector runs over the key's frames and the target keeps the last
    /// gain for any frames beyond it.
    pub fn process(&mut self, key: &[f32], target: &mut [f32], channels: usize) {
        self.advance(key, channels);
        self.apply(target, channels);
    }

    /// The gain (dB, negative when ducked) of the last processed frame.
    pub fn gain_db(&self) -> f64 {
        let gain = self.trace.last().copied().unwrap_or(self.gain).max(1e-9);
        20.0 * gain.log10()
    }

    /// The deepest reduction (dB, positive number) applied over the recorded
    /// block.
    pub fn max_reduction_db(&self) -> f64 {
        let lowest = self
            .trace
            .iter()
            .fold(1.0_f64, |acc, g| acc.min(*g))
            .max(1e-9);
        (-20.0 * lowest.log10()).max(0.0)
    }

    /// Frames the detector has processed in total.
    pub fn frames(&self) -> u64 {
        self.frames
    }

    /// Frames the duck has been actively reducing over the detector's life.
    pub fn ducked_frames(&self) -> u64 {
        self.ducked_frames
    }

    /// The sample rate the detector runs at.
    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }
}

/// Validate a routing matrix against the source list and configured output track count.
fn validate_routes(
    inputs: usize,
    routes: &[SourceRoute],
    max_output_tracks: usize,
) -> Result<(), String> {
    if max_output_tracks == 0 {
        return Err("Invalid audio_ducking max_output_tracks 0: must be at least 1".into());
    }
    if routes.is_empty() {
        return Err("audio_ducking needs at least one routed source".into());
    }
    let mut seen = vec![false; inputs];
    for route in routes {
        if route.source >= inputs {
            return Err(format!(
                "Invalid audio_ducking route: source {} is not in the {} source list",
                route.source, inputs
            ));
        }
        if seen[route.source] {
            return Err(format!(
                "Invalid audio_ducking route: source {} is routed twice",
                route.source
            ));
        }
        seen[route.source] = true;
        if route.track < 1 || route.track > max_output_tracks {
            return Err(format!(
                "Invalid audio_ducking route: track {} must be 1..={max_output_tracks}",
                route.track
            ));
        }
        if !route.gain_db.is_finite() || route.gain_db.abs() > GAIN_MAX_DB {
            return Err(format!(
                "Invalid audio_ducking route: gain_db {} must be a finite number within +-{GAIN_MAX_DB} dB",
                route.gain_db
            ));
        }
    }
    Ok(())
}

/// Bounded worker count for parallelizing independent audio tasks without
/// oversubscribing host CPU cores.
fn worker_count(items: usize) -> usize {
    let cores = thread::available_parallelism()
        .map(|count| count.get())
        .unwrap_or(1);
    cores.max(1).min(items.max(1))
}

/// Resample interleaved f32 audio from `src_rate` to `dst_rate` using the
/// crate's windowed-sinc resampler.
pub fn resample_interleaved(
    samples: &[f32],
    channels: usize,
    src_rate: u32,
    dst_rate: u32,
) -> Result<Vec<f32>, String> {
    if channels == 0 {
        return Err("Invalid audio_ducking channels: expected at least 1".into());
    }
    if src_rate == 0 || dst_rate == 0 {
        return Err("Invalid audio_ducking sample_rate: expected at least 1".into());
    }
    if samples.len() % channels != 0 {
        return Err(format!(
            "Invalid audio_ducking source: {} samples are not a whole number of {channels}-channel frames",
            samples.len()
        ));
    }
    if samples.is_empty() || src_rate == dst_rate {
        return Ok(samples.to_vec());
    }
    Ok(crate::audio_codecs::resample_f32(
        samples, channels, src_rate, dst_rate,
    ))
}

/// Remix interleaved f32 audio from `src_channels` to `dst_channels`.
///
/// Mono-to-stereo preserves exact per-channel RMS (dual mono) so a mono voice
/// key triggers the sidechain at the same dBFS threshold on a stereo bed.
/// Stereo-to-mono averages L and R so dual-mono levels remain unchanged.
/// Multi-channel layouts up to 8 channels use the ITU/broadcast fold matrix;
/// wider layouts fold or zero-extend cleanly without dropping channels.
pub fn remix_interleaved(
    samples: &[f32],
    src_channels: usize,
    dst_channels: usize,
) -> Result<Vec<f32>, String> {
    if src_channels == 0 || dst_channels == 0 {
        return Err("Invalid audio_ducking channels: expected at least 1".into());
    }
    if samples.len() % src_channels != 0 {
        return Err(format!(
            "Invalid audio_ducking source: {} samples are not a whole number of {src_channels}-channel frames",
            samples.len()
        ));
    }
    if samples.is_empty() || src_channels == dst_channels {
        return Ok(samples.to_vec());
    }
    let frames = samples.len() / src_channels;
    if src_channels == 1 && dst_channels == 2 {
        let mut out = Vec::with_capacity(frames * 2);
        for &s in samples {
            out.push(s);
            out.push(s);
        }
        return Ok(out);
    }
    if src_channels == 2 && dst_channels == 1 {
        let mut out = Vec::with_capacity(frames);
        for frame in samples.chunks_exact(2) {
            out.push((frame[0] + frame[1]) * 0.5);
        }
        return Ok(out);
    }
    if src_channels <= 8 && dst_channels <= 8 {
        const HALF_POWER: f64 = std::f64::consts::FRAC_1_SQRT_2;
        #[derive(Clone, Copy, PartialEq, Eq)]
        enum RoleCh {
            Left,
            Right,
            Center,
            Lfe,
            LeftSurround,
            RightSurround,
            BackCenter,
            LeftBack,
            RightBack,
        }
        let roles_of = |count: usize| -> Vec<RoleCh> {
            (0..count)
                .map(|idx| match (count, idx) {
                    (1, _) => RoleCh::Center,
                    (_, 0) => RoleCh::Left,
                    (_, 1) => RoleCh::Right,
                    (3, 2) | (5, 2) | (6, 2) | (7, 2) | (8, 2) => RoleCh::Center,
                    (4, 2) | (5, 3) | (6, 4) | (7, 5) | (8, 4) => RoleCh::LeftSurround,
                    (4, 3) | (5, 4) | (6, 5) | (7, 6) | (8, 5) => RoleCh::RightSurround,
                    (6, 3) | (7, 3) | (8, 3) => RoleCh::Lfe,
                    (7, 4) => RoleCh::BackCenter,
                    (8, 6) => RoleCh::LeftBack,
                    (8, 7) => RoleCh::RightBack,
                    _ => RoleCh::Center,
                })
                .collect()
        };
        let src_roles = roles_of(src_channels);
        let dst_roles = roles_of(dst_channels);
        let has_center = dst_roles.contains(&RoleCh::Center);
        let has_surrounds =
            dst_roles.contains(&RoleCh::LeftSurround) && dst_roles.contains(&RoleCh::RightSurround);
        let has_backs =
            dst_roles.contains(&RoleCh::LeftBack) && dst_roles.contains(&RoleCh::RightBack);
        let has_back_center = dst_roles.contains(&RoleCh::BackCenter);

        let mut matrix: Vec<Vec<(usize, f64)>> = vec![Vec::new(); dst_channels];
        if dst_channels == 1 {
            matrix[0] = src_roles
                .iter()
                .enumerate()
                .filter_map(|(idx, &role)| {
                    let weight = match role {
                        RoleCh::Left | RoleCh::Right => 0.5,
                        RoleCh::Center => 0.353_553_390_593_273_73,
                        RoleCh::LeftSurround
                        | RoleCh::RightSurround
                        | RoleCh::BackCenter
                        | RoleCh::LeftBack
                        | RoleCh::RightBack => 0.25,
                        RoleCh::Lfe => 0.0,
                    };
                    (weight != 0.0).then_some((idx, weight))
                })
                .collect();
        } else {
            for (src_idx, &src_role) in src_roles.iter().enumerate() {
                for (dst_idx, &dst_role) in dst_roles.iter().enumerate() {
                    let weight = match (dst_role, src_role) {
                        (RoleCh::Left, RoleCh::Left) | (RoleCh::Right, RoleCh::Right) => 1.0,
                        (RoleCh::Left, RoleCh::Center) | (RoleCh::Right, RoleCh::Center)
                            if !has_center =>
                        {
                            HALF_POWER
                        }
                        (RoleCh::Left, RoleCh::LeftSurround)
                        | (RoleCh::Right, RoleCh::RightSurround)
                            if !has_surrounds =>
                        {
                            HALF_POWER
                        }
                        (RoleCh::Left, RoleCh::LeftBack) | (RoleCh::Right, RoleCh::RightBack)
                            if !has_backs && !has_surrounds =>
                        {
                            HALF_POWER
                        }
                        (RoleCh::Left, RoleCh::BackCenter)
                        | (RoleCh::Right, RoleCh::BackCenter)
                            if !has_back_center && !has_backs && !has_surrounds =>
                        {
                            0.5
                        }
                        (RoleCh::Center, RoleCh::Center)
                        | (RoleCh::Lfe, RoleCh::Lfe)
                        | (RoleCh::LeftSurround, RoleCh::LeftSurround)
                        | (RoleCh::RightSurround, RoleCh::RightSurround)
                        | (RoleCh::BackCenter, RoleCh::BackCenter)
                        | (RoleCh::LeftBack, RoleCh::LeftBack)
                        | (RoleCh::RightBack, RoleCh::RightBack) => 1.0,
                        (RoleCh::LeftSurround, RoleCh::LeftBack)
                        | (RoleCh::RightSurround, RoleCh::RightBack)
                            if !has_backs =>
                        {
                            HALF_POWER
                        }
                        (RoleCh::LeftSurround, RoleCh::BackCenter)
                        | (RoleCh::RightSurround, RoleCh::BackCenter)
                            if !has_back_center && !has_backs =>
                        {
                            HALF_POWER
                        }
                        (RoleCh::LeftBack, RoleCh::BackCenter)
                        | (RoleCh::RightBack, RoleCh::BackCenter)
                            if !has_back_center =>
                        {
                            HALF_POWER
                        }
                        _ => 0.0,
                    };
                    if weight != 0.0 {
                        matrix[dst_idx].push((src_idx, weight));
                    }
                }
            }
        }
        let mut out = vec![0.0_f32; frames * dst_channels];
        for frame in 0..frames {
            let src_base = frame * src_channels;
            let dst_base = frame * dst_channels;
            for (dst_ch, taps) in matrix.iter().enumerate() {
                let mut sum = 0.0_f64;
                for &(src_ch, weight) in taps {
                    sum += weight * f64::from(samples[src_base + src_ch]);
                }
                out[dst_base + dst_ch] = sum as f32;
            }
        }
        return Ok(out);
    }
    let mut out = vec![0.0_f32; frames * dst_channels];
    if src_channels == 1 {
        for frame in 0..frames {
            let s = samples[frame];
            out[frame * dst_channels] = s;
            if dst_channels >= 2 {
                out[frame * dst_channels + 1] = s;
            }
        }
    } else if dst_channels < src_channels {
        let mut counts = vec![0.0_f64; dst_channels];
        for c in 0..src_channels {
            counts[c % dst_channels] += 1.0;
        }
        for frame in 0..frames {
            let src_base = frame * src_channels;
            let dst_base = frame * dst_channels;
            for c in 0..src_channels {
                let target = c % dst_channels;
                out[dst_base + target] +=
                    (f64::from(samples[src_base + c]) / counts[target]) as f32;
            }
        }
    } else {
        for frame in 0..frames {
            let src_base = frame * src_channels;
            let dst_base = frame * dst_channels;
            out[dst_base..dst_base + src_channels]
                .copy_from_slice(&samples[src_base..src_base + src_channels]);
        }
    }
    Ok(out)
}

/// Conform one interleaved source to `(dst_rate, dst_channels)` by resampling
/// and remixing in whichever order minimizes work while preserving linearity.
pub fn conform_source(
    samples: &[f32],
    src_rate: u32,
    src_channels: usize,
    dst_rate: u32,
    dst_channels: usize,
) -> Result<Vec<f32>, String> {
    if src_channels == 0 || dst_channels == 0 {
        return Err("Invalid audio_ducking channels: expected at least 1".into());
    }
    if src_rate == 0 || dst_rate == 0 {
        return Err("Invalid audio_ducking sample_rate: expected at least 1".into());
    }
    if samples.len() % src_channels != 0 {
        return Err(format!(
            "Invalid audio_ducking source: {} samples are not a whole number of {src_channels}-channel frames",
            samples.len()
        ));
    }
    if src_rate == dst_rate && src_channels == dst_channels {
        return Ok(samples.to_vec());
    }
    if dst_channels < src_channels {
        let remixed = remix_interleaved(samples, src_channels, dst_channels)?;
        resample_interleaved(&remixed, dst_channels, src_rate, dst_rate)
    } else {
        let resampled = resample_interleaved(samples, src_channels, src_rate, dst_rate)?;
        remix_interleaved(&resampled, src_channels, dst_channels)
    }
}

/// Conform mixed-rate / mixed-channel sources in parallel to the highest
/// sample rate and channel count present, then route and duck them.
pub fn route_and_duck_mixed(
    inputs: &[MixedSourceInput],
    routes: &[SourceRoute],
    settings: &DuckSettings,
    duck: bool,
) -> Result<RoutingOutput, String> {
    if inputs.is_empty() {
        return Err("audio_ducking needs at least one source".into());
    }
    for input in inputs {
        if input.sample_rate == 0 {
            return Err(format!(
                "Invalid audio_ducking source {}: sample_rate must be at least 1",
                input.label
            ));
        }
        if input.channels == 0 {
            return Err(format!(
                "Invalid audio_ducking source {}: channels must be at least 1",
                input.label
            ));
        }
        if input.samples.len() % input.channels != 0 {
            return Err(format!(
                "Invalid audio_ducking source {}: {} samples are not a whole number of {}-channel frames",
                input.label,
                input.samples.len(),
                input.channels
            ));
        }
    }
    let target_rate = inputs
        .iter()
        .map(|input| input.sample_rate)
        .max()
        .unwrap_or(48_000);
    let target_channels = inputs.iter().map(|input| input.channels).max().unwrap_or(1);

    let workers = worker_count(inputs.len());
    let conformed: Vec<Vec<f32>> = if workers <= 1 || inputs.len() <= 1 {
        inputs
            .iter()
            .map(|input| {
                conform_source(
                    input.samples,
                    input.sample_rate,
                    input.channels,
                    target_rate,
                    target_channels,
                )
            })
            .collect::<Result<Vec<_>, String>>()?
    } else {
        let chunk_size = inputs.len().div_ceil(workers).max(1);
        let mut results: Vec<Vec<f32>> = Vec::with_capacity(inputs.len());
        thread::scope(|scope| -> Result<(), String> {
            let mut handles = Vec::new();
            for chunk in inputs.chunks(chunk_size) {
                handles.push(scope.spawn(move || -> Result<Vec<Vec<f32>>, String> {
                    chunk
                        .iter()
                        .map(|input| {
                            conform_source(
                                input.samples,
                                input.sample_rate,
                                input.channels,
                                target_rate,
                                target_channels,
                            )
                        })
                        .collect()
                }));
            }
            for handle in handles {
                let batch = handle
                    .join()
                    .map_err(|_| "audio_ducking conform worker panicked".to_string())??;
                results.extend(batch);
            }
            Ok(())
        })?;
        results
    };

    let shared_inputs: Vec<SourceInput> = inputs
        .iter()
        .zip(conformed.iter())
        .map(|(input, samples)| SourceInput {
            samples,
            role: input.role,
            label: input.label.clone(),
        })
        .collect();
    route_and_duck(
        &shared_inputs,
        routes,
        settings,
        target_rate,
        target_channels,
        duck,
    )
}

/// Route every source to its output track and monitor bus, ducking the
/// `ducked` sources by the summed `key` sources when `duck` is set.
///
/// Every source shares one sample rate and channel count (call
/// [`route_and_duck_mixed`] or [`conform_source`] first for mixed formats).
/// A source shorter than the longest is zero-padded on its own track.
/// Independent ducked sources and output tracks execute in parallel across
/// bounded CPU workers while preserving deterministic ordering.
pub fn route_and_duck(
    inputs: &[SourceInput],
    routes: &[SourceRoute],
    settings: &DuckSettings,
    sample_rate: u32,
    channels: usize,
    duck: bool,
) -> Result<RoutingOutput, String> {
    let max_workers = worker_count(inputs.len().max(routes.len() + 1));
    route_and_duck_with_workers(
        inputs,
        routes,
        settings,
        sample_rate,
        channels,
        duck,
        max_workers,
    )
}

fn route_and_duck_with_workers(
    inputs: &[SourceInput],
    routes: &[SourceRoute],
    settings: &DuckSettings,
    sample_rate: u32,
    channels: usize,
    duck: bool,
    max_workers: usize,
) -> Result<RoutingOutput, String> {
    if inputs.is_empty() {
        return Err("audio_ducking needs at least one source".into());
    }
    if channels == 0 {
        return Err("Invalid audio_ducking channels: expected at least 1".into());
    }
    if sample_rate == 0 {
        return Err("Invalid audio_ducking sample_rate: expected at least 1".into());
    }
    validate_routes(inputs.len(), routes, settings.max_output_tracks)?;
    let mut frames_per_source = Vec::with_capacity(inputs.len());
    let mut frames = 0usize;
    for input in inputs {
        if input.samples.len() % channels != 0 {
            return Err(format!(
                "Invalid audio_ducking source {}: {} samples are not a whole number of {channels}-channel frames",
                input.label,
                input.samples.len()
            ));
        }
        let source_frames = input.samples.len() / channels;
        frames = frames.max(source_frames);
        frames_per_source.push(source_frames);
    }
    if duck && !inputs.iter().any(|input| input.role == Role::Key) {
        return Err(
            "Invalid audio_ducking duck: at least one source must carry the key role".into(),
        );
    }

    let total = frames * channels;
    let mut engine = DuckEngine::new(settings, sample_rate);
    // Ducked copies are scaled in parallel once the detector's sequential
    // recurrence has produced the immutable gain trace.
    let mut ducked: Vec<Option<Vec<f32>>> = vec![None; inputs.len()];
    if duck {
        let mut key = vec![0.0_f32; total];
        for input in inputs {
            if input.role != Role::Key {
                continue;
            }
            for (slot, sample) in key
                .iter_mut()
                .zip(input.samples.iter().take(input.samples.len()))
            {
                *slot += *sample;
            }
        }
        engine.advance(&key, channels);
        let ducked_indices: Vec<usize> = inputs
            .iter()
            .enumerate()
            .filter_map(|(idx, input)| (input.role == Role::Ducked).then_some(idx))
            .collect();
        let workers = max_workers.max(1).min(ducked_indices.len().max(1));
        if workers <= 1 || ducked_indices.len() <= 1 {
            for idx in ducked_indices {
                let mut copy = inputs[idx].samples.to_vec();
                engine.apply(&mut copy, channels);
                ducked[idx] = Some(copy);
            }
        } else {
            let engine_ref = &engine;
            let chunk_size = ducked_indices.len().div_ceil(workers).max(1);
            thread::scope(|scope| {
                let mut handles = Vec::new();
                for chunk in ducked_indices.chunks(chunk_size) {
                    handles.push(scope.spawn(move || {
                        let mut batch = Vec::with_capacity(chunk.len());
                        for &idx in chunk {
                            let mut copy = inputs[idx].samples.to_vec();
                            engine_ref.apply(&mut copy, channels);
                            batch.push((idx, copy));
                        }
                        batch
                    }));
                }
                for handle in handles {
                    let batch = handle
                        .join()
                        .expect("audio_ducking duck-apply worker finished");
                    for (idx, copy) in batch {
                        ducked[idx] = Some(copy);
                    }
                }
            });
        }
    }

    // Index routes by source so track and monitor workers look up O(1) without
    // scanning, and group sources by output track in deterministic order.
    let mut route_by_source: Vec<Option<&SourceRoute>> = vec![None; inputs.len()];
    let mut plan: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for route in routes {
        route_by_source[route.source] = Some(route);
        plan.entry(route.track).or_default().push(route.source);
    }
    for sources in plan.values_mut() {
        sources.sort_unstable();
    }
    let ordered_plan: Vec<(usize, Vec<usize>)> = plan.into_iter().collect();
    // Validate every referenced source has a route before spawning workers.
    for (_, sources) in &ordered_plan {
        for &index in sources {
            if route_by_source[index].is_none() {
                return Err(format!(
                    "Invalid audio_ducking route: source {index} is not routed"
                ));
            }
        }
    }
    for index in 0..inputs.len() {
        if route_by_source[index].is_none() {
            return Err(format!(
                "Invalid audio_ducking route: source {index} is not routed"
            ));
        }
    }

    let source_samples = |index: usize| -> &[f32] {
        match ducked.get(index) {
            Some(Some(copy)) => copy,
            _ => inputs[index].samples,
        }
    };

    // Build all independent output tracks and the monitor bus in parallel
    // while keeping deterministic source summation order per buffer.
    let total_tasks = ordered_plan.len() + 1;
    let workers = max_workers.max(1).min(total_tasks.max(1));
    let (track_samples, monitor): (Vec<Vec<f32>>, Vec<f32>) = if workers <= 1 || total_tasks <= 1 {
        let mut track_bufs = Vec::with_capacity(ordered_plan.len());
        let mut monitor = vec![0.0_f32; total];
        for (_, sources) in &ordered_plan {
            let mut buffer = vec![0.0_f32; total];
            for &index in sources {
                let route = route_by_source[index].unwrap();
                let gain = if route.mute {
                    0.0
                } else {
                    10.0_f64.powf(route.gain_db / 20.0) as f32
                };
                let samples = source_samples(index);
                let sample_count = frames_per_source[index] * channels;
                for i in 0..sample_count {
                    buffer[i] += samples[i] * gain;
                }
                if route.monitor && !route.mute {
                    for i in 0..sample_count {
                        monitor[i] += samples[i] * gain;
                    }
                }
            }
            track_bufs.push(buffer);
        }
        (track_bufs, monitor)
    } else {
        let ordered_ref = &ordered_plan;
        let route_ref = &route_by_source;
        let frames_ref = &frames_per_source;
        let ducked_ref = &ducked;
        let track_workers = (workers - 1).max(1).min(ordered_plan.len().max(1));
        let chunk_size = ordered_plan.len().div_ceil(track_workers).max(1);
        thread::scope(|scope| {
            let monitor_handle = scope.spawn(move || {
                let mut monitor = vec![0.0_f32; total];
                for (_, sources) in ordered_ref {
                    for &index in sources {
                        let route = route_ref[index].unwrap();
                        if !route.monitor || route.mute {
                            continue;
                        }
                        let gain = 10.0_f64.powf(route.gain_db / 20.0) as f32;
                        let samples: &[f32] = match ducked_ref.get(index) {
                            Some(Some(copy)) => copy,
                            _ => inputs[index].samples,
                        };
                        let sample_count = frames_ref[index] * channels;
                        for i in 0..sample_count {
                            monitor[i] += samples[i] * gain;
                        }
                    }
                }
                monitor
            });
            let mut handles = Vec::new();
            for chunk in ordered_ref.chunks(chunk_size) {
                handles.push(scope.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    for (_, sources) in chunk {
                        let mut buffer = vec![0.0_f32; total];
                        for &index in sources {
                            let route = route_ref[index].unwrap();
                            let gain = if route.mute {
                                0.0
                            } else {
                                10.0_f64.powf(route.gain_db / 20.0) as f32
                            };
                            let samples: &[f32] = match ducked_ref.get(index) {
                                Some(Some(copy)) => copy,
                                _ => inputs[index].samples,
                            };
                            let sample_count = frames_ref[index] * channels;
                            for i in 0..sample_count {
                                buffer[i] += samples[i] * gain;
                            }
                        }
                        out.push(buffer);
                    }
                    out
                }));
            }
            let mut track_bufs = Vec::with_capacity(ordered_plan.len());
            for handle in handles {
                track_bufs.extend(handle.join().expect("audio_ducking track worker finished"));
            }
            let monitor = monitor_handle
                .join()
                .expect("audio_ducking monitor worker finished");
            (track_bufs, monitor)
        })
    };

    let tracks: Vec<TrackPlan> = ordered_plan
        .into_iter()
        .map(|(track, sources)| TrackPlan { track, sources })
        .collect();

    let mut stats = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let route = route_by_source[index].unwrap();
        stats.push(SourceStats {
            index,
            label: input.label.clone(),
            role: input.role.as_str(),
            track: route.track,
            frames: frames_per_source[index],
            gain_db: route.gain_db,
            muted: route.mute,
            ducked_frames: if duck && input.role == Role::Ducked {
                engine.ducked_frames() as usize
            } else {
                0
            },
            max_reduction_db: if duck && input.role == Role::Ducked {
                engine.max_reduction_db()
            } else {
                0.0
            },
        });
    }
    Ok(RoutingOutput {
        sample_rate,
        channels,
        frames,
        tracks,
        track_samples,
        monitor,
        stats,
    })
}

/// The status report the `status` action answers with: the effective ducking
/// controls and configured track count, with no file access at all.
pub fn status_report(settings: &DuckSettings) -> Value {
    json!({
        "operation": "audio_ducking",
        "action": "status",
        "max_output_tracks": settings.max_output_tracks,
        "actions": ["duck", "route", "status"],
        "roles": ["key", "ducked"],
        "ducking": {
            "threshold_db": settings.threshold_db,
            "ratio": settings.ratio,
            "amount_db": settings.amount_db,
            "attack_ms": settings.attack_ms,
            "release_ms": settings.release_ms,
            "hold_ms": settings.hold_ms,
        },
    })
}

/// Refuse a saved operation document that names a field the operation does
/// not read, then validate every field it does carry.
pub fn validate_defaults(values: &serde_json::Map<String, Value>) -> Result<(), String> {
    for (key, value) in values {
        if !SAVED_DEFAULT_FIELDS.contains(&key.as_str()) {
            return Err(format!("Unknown audio_ducking field {key:?}"));
        }
        if value.is_null() {
            return Err(format!(
                "audio_ducking: saved default `{key}` cannot be null"
            ));
        }
    }
    DuckSettings::from_values(&Value::Object(values.clone()))?;
    Ok(())
}

/// Validate one saved dotted `audio_ducking.*` setting value.
///
/// `enabled` is the live-capture toggle: the registry carries it so the
/// live path can be switched on, but the offline operation never reads it,
/// so it is validated as a plain boolean and kept out of the request-field
/// allowlist.
pub fn validate_default_field(field: &str, value: Value) -> Result<(), String> {
    if field == "enabled" {
        return match value {
            Value::Bool(_) => Ok(()),
            _ => Err(format!(
                "Invalid audio_ducking enabled: expected a boolean, got {value}"
            )),
        };
    }
    if !SAVED_DEFAULT_FIELDS.contains(&field) {
        return Err(format!("Unknown audio_ducking field {field:?}"));
    }
    if value.is_null() {
        return Err(format!(
            "audio_ducking: saved default `{field}` cannot be null"
        ));
    }
    let mut object = serde_json::Map::new();
    object.insert(field.to_owned(), value);
    DuckSettings::from_values(&Value::Object(object))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tone(frames: usize, channels: usize, amplitude: f32, hz: f64, rate: u32) -> Vec<f32> {
        let mut samples = Vec::with_capacity(frames * channels);
        for frame in 0..frames {
            let t = frame as f64 / rate as f64;
            let value = (2.0 * std::f64::consts::PI * hz * t).sin() as f32 * amplitude;
            for _ in 0..channels {
                samples.push(value);
            }
        }
        samples
    }

    fn settings() -> DuckSettings {
        DuckSettings::default()
    }

    #[test]
    fn default_settings_carry_the_documented_broadcast_values() {
        let settings = settings();
        assert_eq!(settings.threshold_db, -24.0);
        assert_eq!(settings.ratio, 4.0);
        assert_eq!(settings.amount_db, 18.0);
        assert_eq!(settings.attack_ms, 10.0);
        assert_eq!(settings.release_ms, 250.0);
        assert_eq!(settings.hold_ms, 120.0);
        assert_eq!(settings.max_output_tracks, DEFAULT_OUTPUT_TRACKS);
        assert_eq!(DEFAULT_OUTPUT_TRACKS, 6);
    }

    #[test]
    fn from_values_defaults_and_reads_explicit_controls() {
        let defaults = DuckSettings::from_values(&json!({})).unwrap();
        assert_eq!(defaults, settings());
        let explicit = DuckSettings::from_values(&json!({
            "threshold_db": -30.0,
            "ratio": 8.0,
            "amount_db": 12.0,
            "attack_ms": 5.0,
            "release_ms": 500.0,
            "hold_ms": 0.0,
            "max_output_tracks": 16,
        }))
        .unwrap();
        assert_eq!(explicit.threshold_db, -30.0);
        assert_eq!(explicit.ratio, 8.0);
        assert_eq!(explicit.amount_db, 12.0);
        assert_eq!(explicit.attack_ms, 5.0);
        assert_eq!(explicit.release_ms, 500.0);
        assert_eq!(explicit.hold_ms, 0.0);
        assert_eq!(explicit.max_output_tracks, 16);
    }

    #[test]
    fn validate_refuses_out_of_range_controls() {
        let base = settings();
        let cases: Vec<(fn(&mut DuckSettings), &str)> = vec![
            (|s| s.threshold_db = -71.0, "threshold"),
            (|s| s.threshold_db = 1.0, "threshold"),
            (|s| s.ratio = 0.5, "ratio"),
            (|s| s.ratio = 21.0, "ratio"),
            (|s| s.amount_db = -1.0, "amount"),
            (|s| s.amount_db = 41.0, "amount"),
            (|s| s.attack_ms = 0.0, "attack"),
            (|s| s.attack_ms = 1001.0, "attack"),
            (|s| s.release_ms = 0.0, "release"),
            (|s| s.release_ms = 5001.0, "release"),
            (|s| s.hold_ms = -1.0, "hold"),
            (|s| s.hold_ms = 5001.0, "hold"),
            (|s| s.ratio = f64::NAN, "finite"),
            (|s| s.max_output_tracks = 0, "max_output_tracks"),
        ];
        for (mutate, needle) in cases {
            let mut candidate = base;
            mutate(&mut candidate);
            let error = candidate.validate().unwrap_err();
            assert!(error.contains(needle), "{needle} missing from {error:?}");
        }
        assert!(base.validate().is_ok());
    }

    #[test]
    fn number_field_refuses_non_numbers() {
        let error = DuckSettings::from_values(&json!({"ratio": "four"})).unwrap_err();
        assert!(error.contains("ratio"), "{error:?}");
    }

    #[test]
    fn role_parsing_accepts_key_and_ducked_only() {
        assert_eq!(Role::parse("key").unwrap(), Role::Key);
        assert_eq!(Role::parse("Ducked").unwrap(), Role::Ducked);
        assert_eq!(Role::parse(" ducked ").unwrap(), Role::Ducked);
        assert!(Role::parse("voice").is_err());
        assert_eq!(Role::Key.as_str(), "key");
        assert_eq!(Role::Ducked.as_str(), "ducked");
    }

    #[test]
    fn engine_ducks_a_loud_key_to_the_ratio_command() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        // One second of full-scale tone: its frame RMS settles near the mean
        // rectified level of a sine (about -3.9 dBFS), 20 dB over the -24 dB
        // threshold, so the 4:1 ratio commands about 15 dB and the 18 dB
        // amount cap never binds.
        let key = tone(48_000, 1, 1.0, 1_000.0, 48_000);
        engine.advance(&key, 1);
        let gain_db = engine.gain_db();
        assert!(gain_db < -13.0, "expected a deep duck, got {gain_db} dB");
        assert!(
            gain_db > -17.0,
            "duck went past the ratio command: {gain_db} dB"
        );
        assert!(
            engine.ducked_frames() > 47_000,
            "duck not held: {}",
            engine.ducked_frames()
        );
        assert!((engine.max_reduction_db() - 15.0).abs() < 1.5);
    }

    #[test]
    fn engine_holds_then_releases_after_the_key_goes_quiet() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        let key = tone(48_000, 1, 1.0, 1_000.0, 48_000);
        engine.advance(&key, 1);
        let ducked = engine.gain_db();
        // 30 ms of silence: the detector has fallen below the threshold and
        // the hold has taken over, so the duck is still deep.
        let silence = vec![0.0_f32; 48_000 * 30 / 1000];
        engine.advance(&silence, 1);
        assert!(
            engine.gain_db() < -12.0,
            "the duck opened during the hold: {} dB after {} dB",
            engine.gain_db(),
            ducked
        );
        // One second more of silence is past the hold and the release.
        let silence = vec![0.0_f32; 48_000];
        engine.advance(&silence, 1);
        assert!(
            engine.gain_db() > -0.5,
            "release did not reopen: {}",
            engine.gain_db()
        );
    }

    #[test]
    fn engine_hold_keeps_the_duck_closed_longer_than_a_short_hold() {
        let long = DuckSettings {
            hold_ms: 5_000.0,
            ..settings()
        };
        let mut held = DuckEngine::new(&long, 48_000);
        let mut released = DuckEngine::new(&settings(), 48_000);
        let key = tone(48_000, 1, 1.0, 1_000.0, 48_000);
        held.advance(&key, 1);
        released.advance(&key, 1);
        // 300 ms of silence: past the 120 ms hold and into its release, but
        // still inside the 5 s hold, which freezes the duck where it stands.
        let silence = vec![0.0_f32; 48_000 * 300 / 1000];
        held.advance(&silence, 1);
        released.advance(&silence, 1);
        assert!(
            held.gain_db() < released.gain_db() - 1.0,
            "hold did not keep the duck closed: {} vs {} dB",
            held.gain_db(),
            released.gain_db()
        );
    }

    #[test]
    fn engine_state_persists_across_blocks() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        let key = tone(480, 1, 1.0, 1_000.0, 48_000);
        engine.advance(&key, 1);
        let first = engine.gain_db();
        assert!(first < -4.0, "attack did not start: {first} dB");
        assert!(first > -16.0, "attack closed instantly: {first} dB");
        engine.advance(&key, 1);
        let second = engine.gain_db();
        assert!(
            second < first,
            "state did not persist: {first} then {second} dB"
        );
    }

    #[test]
    fn engine_keeps_a_quiet_key_open() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        // -40 dBFS is below the -24 dB threshold: the duck never closes.
        let key = tone(48_000, 1, 0.01, 1_000.0, 48_000);
        engine.advance(&key, 1);
        assert!(engine.gain_db() > -0.5);
        assert_eq!(engine.ducked_frames(), 0);
    }

    #[test]
    fn apply_scales_a_target_by_the_recorded_gain() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        let key = tone(48_000, 2, 1.0, 1_000.0, 48_000);
        engine.advance(&key, 2);
        let mut target = vec![1.0_f32; 48_000 * 2];
        engine.apply(&mut target, 2);
        let expected = 10.0_f64.powf(engine.gain_db() / 20.0) as f32;
        // The detector needs a few milliseconds to engage, so the check lands
        // on the converged tail, and every sample stays within full scale.
        for (index, sample) in target.iter().enumerate() {
            assert!(
                *sample <= 1.0,
                "gain exceeded full scale at {index}: {sample}"
            );
            if index >= 47_000 {
                assert!(
                    (sample - expected).abs() < 0.01,
                    "gain not applied at {index}: {sample} vs {expected}"
                );
            }
        }
    }

    #[test]
    fn apply_keeps_the_last_gain_for_frames_past_the_key() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        let key = tone(4_800, 1, 1.0, 1_000.0, 48_000);
        engine.advance(&key, 1);
        let last = engine.gain_db();
        // A target twice as long as its key: the extra frames keep the last gain.
        let mut target = vec![1.0_f32; 9_600];
        engine.apply(&mut target, 1);
        let expected = 10.0_f64.powf(last / 20.0) as f32;
        for (index, sample) in target.iter().enumerate() {
            if index >= 4_800 {
                assert!(
                    (*sample - expected).abs() < 0.01,
                    "tail gain lost at {index}"
                );
            }
        }
    }

    #[test]
    fn process_combines_advance_and_apply() {
        let mut engine = DuckEngine::new(&settings(), 48_000);
        let key = tone(48_000, 1, 1.0, 1_000.0, 48_000);
        let mut target = vec![0.5_f32; 48_000];
        engine.process(&key, &mut target, 1);
        let expected = 0.5 * 10.0_f64.powf(engine.gain_db() / 20.0) as f32;
        assert!((target[47_999] - expected).abs() < 0.01);
    }

    fn route(source: usize, track: usize) -> SourceRoute {
        SourceRoute {
            source,
            track,
            monitor: false,
            gain_db: 0.0,
            mute: false,
        }
    }

    #[test]
    fn routing_sends_every_source_to_its_own_track_and_preserves_audio() {
        let rate = 48_000;
        let key = tone(48_000, 2, 1.0, 1_000.0, rate);
        let music_a = tone(48_000, 2, 0.5, 440.0, rate);
        let music_b = tone(24_000, 2, 0.5, 220.0, rate);
        let inputs = vec![
            SourceInput {
                samples: &key,
                role: Role::Key,
                label: "voice.wav".into(),
            },
            SourceInput {
                samples: &music_a,
                role: Role::Ducked,
                label: "music_a.wav".into(),
            },
            SourceInput {
                samples: &music_b,
                role: Role::Ducked,
                label: "music_b.wav".into(),
            },
        ];
        let routes = vec![route(0, 1), route(1, 2), route(2, 3)];
        let output = route_and_duck(&inputs, &routes, &settings(), rate, 2, false).unwrap();
        assert_eq!(output.frames, 48_000);
        assert_eq!(output.tracks.len(), 3);
        assert_eq!(output.tracks[0].track, 1);
        assert_eq!(output.tracks[0].sources, vec![0]);
        assert_eq!(output.tracks[2].track, 3);
        // The short source keeps its frames and is zero-padded, never truncated.
        assert_eq!(output.stats[2].frames, 24_000);
        let tail = &output.track_samples[2][24_000 * 2..];
        assert!(tail.iter().all(|&sample| sample == 0.0));
        // The program is the plain sum of the tracks.
        let program = output.program();
        assert_eq!(program.len(), 48_000 * 2);
        for (index, sample) in program.iter().enumerate() {
            let sum: f32 = output.track_samples.iter().map(|t| t[index]).sum();
            assert!(
                (sample - sum).abs() < 1e-6,
                "program is not the track sum at {index}"
            );
        }
        // Every source is audited once with its own track and frames.
        assert_eq!(output.stats.len(), 3);
        assert_eq!(output.stats[0].track, 1);
        assert_eq!(output.stats[1].frames, 48_000);
        assert!(output.stats.iter().all(|stat| stat.ducked_frames == 0));
    }

    #[test]
    fn ducking_lowers_the_ducked_source_but_never_the_key() {
        let rate = 48_000;
        let key = tone(48_000, 1, 1.0, 1_000.0, rate);
        let music = tone(48_000, 1, 0.5, 440.0, rate);
        let inputs = vec![
            SourceInput {
                samples: &key,
                role: Role::Key,
                label: "voice.wav".into(),
            },
            SourceInput {
                samples: &music,
                role: Role::Ducked,
                label: "music.wav".into(),
            },
        ];
        let routes = vec![route(0, 1), route(1, 2)];
        let output = route_and_duck(&inputs, &routes, &settings(), rate, 1, true).unwrap();
        let energy = |samples: &[f32]| samples.iter().map(|s| s * s).sum::<f32>();
        assert!(
            energy(&output.track_samples[1]) < energy(&music),
            "the ducked bed was not lowered"
        );
        assert!(energy(&output.track_samples[1]) > 0.0);
        // The key track is untouched by the duck.
        assert_eq!(&output.track_samples[0], &key[..]);
        assert!(output.stats[1].ducked_frames > 47_000);
        assert!(output.stats[1].max_reduction_db > 10.0);
        assert_eq!(output.stats[0].ducked_frames, 0);
    }

    #[test]
    fn duck_without_a_key_source_is_refused() {
        let rate = 48_000;
        let music = tone(4_800, 1, 0.5, 440.0, rate);
        let inputs = vec![SourceInput {
            samples: &music,
            role: Role::Ducked,
            label: "music.wav".into(),
        }];
        let routes = vec![route(0, 1)];
        let error = route_and_duck(&inputs, &routes, &settings(), rate, 1, true).unwrap_err();
        assert!(error.contains("key"), "{error:?}");
    }

    #[test]
    fn mute_silences_a_source_without_dropping_its_frames() {
        let rate = 48_000;
        let key = tone(4_800, 1, 1.0, 1_000.0, rate);
        let music = tone(4_800, 1, 0.5, 440.0, rate);
        let inputs = vec![
            SourceInput {
                samples: &key,
                role: Role::Key,
                label: "voice.wav".into(),
            },
            SourceInput {
                samples: &music,
                role: Role::Ducked,
                label: "music.wav".into(),
            },
        ];
        let mut muted = route(1, 2);
        muted.mute = true;
        let output =
            route_and_duck(&inputs, &[route(0, 1), muted], &settings(), rate, 1, false).unwrap();
        assert!(output.track_samples[1].iter().all(|&sample| sample == 0.0));
        assert_eq!(output.stats[1].frames, 4_800);
        assert!(output.stats[1].muted);
    }

    #[test]
    fn monitor_carries_only_the_monitored_sources() {
        let rate = 48_000;
        let key = tone(4_800, 1, 1.0, 1_000.0, rate);
        let music = tone(4_800, 1, 0.5, 440.0, rate);
        let inputs = vec![
            SourceInput {
                samples: &key,
                role: Role::Key,
                label: "voice.wav".into(),
            },
            SourceInput {
                samples: &music,
                role: Role::Ducked,
                label: "music.wav".into(),
            },
        ];
        let mut monitored = route(1, 2);
        monitored.monitor = true;
        let output = route_and_duck(
            &inputs,
            &[route(0, 1), monitored],
            &settings(),
            rate,
            1,
            false,
        )
        .unwrap();
        assert_eq!(&output.monitor, &music[..]);
    }

    #[test]
    fn per_source_gain_and_pan_free_routing_respect_the_matrix() {
        let rate = 48_000;
        let key = tone(4_800, 1, 1.0, 1_000.0, rate);
        let inputs = vec![SourceInput {
            samples: &key,
            role: Role::Key,
            label: "voice.wav".into(),
        }];
        let mut cut = route(0, 1);
        cut.gain_db = -6.0;
        let output = route_and_duck(&inputs, &[cut], &settings(), rate, 1, false).unwrap();
        let half = 10.0_f64.powf(-6.0 / 20.0) as f32;
        for (index, sample) in output.track_samples[0].iter().enumerate() {
            assert!(
                (sample - key[index] * half).abs() < 1e-6,
                "gain not applied at {index}"
            );
        }
    }

    #[test]
    fn invalid_routes_are_refused_with_field_names() {
        let rate = 48_000;
        let key = tone(480, 1, 1.0, 1_000.0, rate);
        let inputs = vec![SourceInput {
            samples: &key,
            role: Role::Key,
            label: "voice.wav".into(),
        }];
        let cases: Vec<(Vec<SourceRoute>, &str)> = vec![
            (vec![], "at least one routed source"),
            (vec![route(1, 1)], "source 1"),
            (vec![route(0, 7)], "track 7"),
            (vec![route(0, 1), route(0, 2)], "routed twice"),
        ];
        for (routes, needle) in cases {
            let error = route_and_duck(&inputs, &routes, &settings(), rate, 1, false).unwrap_err();
            assert!(error.contains(needle), "{needle} missing from {error:?}");
        }
        let mut loud = route(0, 1);
        loud.gain_db = 30.0;
        let error = route_and_duck(&inputs, &[loud], &settings(), rate, 1, false).unwrap_err();
        assert!(error.contains("gain_db"), "{error:?}");
        // Samples that are not whole frames are refused.
        let ragged = vec![0.0_f32; 5];
        let ragged_inputs = vec![SourceInput {
            samples: &ragged,
            role: Role::Key,
            label: "ragged.wav".into(),
        }];
        let error = route_and_duck(&ragged_inputs, &[route(0, 1)], &settings(), rate, 2, false)
            .unwrap_err();
        assert!(error.contains("ragged.wav"), "{error:?}");
    }

    #[test]
    fn status_report_and_saved_defaults_validate() {
        let report = status_report(&settings());
        assert_eq!(report["operation"], "audio_ducking");
        assert_eq!(report["action"], "status");
        assert_eq!(report["max_output_tracks"], 6);
        assert_eq!(report["ducking"]["threshold_db"], -24.0);
        assert_eq!(report["ducking"]["hold_ms"], 120.0);

        let mut saved = serde_json::Map::new();
        saved.insert("threshold_db".into(), json!(-30.0));
        saved.insert("hold_ms".into(), json!(0.0));
        saved.insert("max_output_tracks".into(), json!(16));
        assert!(validate_defaults(&saved).is_ok());
        saved.insert("mystery".into(), json!(1.0));
        assert!(validate_defaults(&saved).unwrap_err().contains("mystery"));

        assert!(validate_default_field("ratio", json!(6.0)).is_ok());
        assert!(validate_default_field("ratio", json!(0.2))
            .unwrap_err()
            .contains("ratio"));
        assert!(validate_default_field("max_output_tracks", json!(12)).is_ok());
        assert!(validate_default_field("max_output_tracks", json!(128)).is_ok());
        assert!(validate_default_field("max_output_tracks", json!(0))
            .unwrap_err()
            .contains("max_output_tracks"));
        assert!(validate_default_field("max_output_tracks", json!(-4))
            .unwrap_err()
            .contains("max_output_tracks"));
        assert!(validate_default_field("mystery", json!(1.0))
            .unwrap_err()
            .contains("mystery"));

        let custom = DuckSettings {
            max_output_tracks: 24,
            ..settings()
        };
        assert_eq!(status_report(&custom)["max_output_tracks"], 24);

        // The live-capture toggle validates as a plain boolean; the offline
        // operation document refuses it because the operation never reads it.
        assert!(validate_default_field("enabled", json!(true)).is_ok());
        assert!(validate_default_field("enabled", json!(false)).is_ok());
        assert!(validate_default_field("enabled", json!("yes"))
            .unwrap_err()
            .contains("enabled"));
        saved.clear();
        saved.insert("enabled".into(), json!(true));
        assert!(validate_defaults(&saved).unwrap_err().contains("enabled"));
    }

    #[test]
    fn mixed_sample_rates_and_channels_resample_and_remix_into_shared_program() {
        // 22.05 kHz mono voice key + 48 kHz stereo music bed, 0.5 seconds each.
        let voice_mono_22k = tone(11_025, 1, 0.5, 440.0, 22_050);
        let music_stereo_48k = tone(24_000, 2, 0.4, 220.0, 48_000);
        let inputs = vec![
            MixedSourceInput {
                samples: &music_stereo_48k,
                sample_rate: 48_000,
                channels: 2,
                role: Role::Ducked,
                label: "music_48k_stereo.wav".into(),
            },
            MixedSourceInput {
                samples: &voice_mono_22k,
                sample_rate: 22_050,
                channels: 1,
                role: Role::Key,
                label: "voice_22k_mono.wav".into(),
            },
        ];
        let mut r0 = route(0, 1);
        r0.monitor = true;
        let mut r1 = route(1, 2);
        r1.monitor = true;
        let out = route_and_duck_mixed(&inputs, &[r0, r1], &settings(), true).unwrap();
        assert_eq!(out.sample_rate, 48_000);
        assert_eq!(out.channels, 2);
        assert_eq!(out.frames, 24_000);
        assert_eq!(out.track_samples[0].len(), 24_000 * 2);
        assert_eq!(out.track_samples[1].len(), 24_000 * 2);
        assert!(
            out.stats[0].ducked_frames > 20_000,
            "resampled mono voice key must duck stereo music bed, got {}",
            out.stats[0].ducked_frames
        );
        assert!(
            out.stats[0].max_reduction_db > 6.0,
            "expected >6 dB ducking reduction, got {}",
            out.stats[0].max_reduction_db
        );
        // Mono voice upmixed to stereo must stay balanced across L and R.
        for frame in (100..23_900).step_by(97) {
            let l = out.track_samples[1][frame * 2];
            let r = out.track_samples[1][frame * 2 + 1];
            assert!(
                (l - r).abs() < 1e-6,
                "dual-mono upmix must match L and R at frame {frame}: {l} vs {r}"
            );
        }
    }

    #[test]
    fn remix_interleaved_covers_stereo_to_mono_and_surround_layouts() {
        // Stereo dual-mono -> mono preserves exact amplitude.
        let stereo = tone(1_000, 2, 0.5, 440.0, 48_000);
        let mono = remix_interleaved(&stereo, 2, 1).unwrap();
        assert_eq!(mono.len(), 1_000);
        for i in 0..1_000 {
            assert!((mono[i] - stereo[i * 2]).abs() < 1e-6);
        }
        // Stereo -> 5.1 maps L/R to channels 0/1 cleanly.
        let surround = remix_interleaved(&stereo, 2, 6).unwrap();
        assert_eq!(surround.len(), 6_000);
        for i in 0..1_000 {
            assert!((surround[i * 6] - stereo[i * 2]).abs() < 1e-6);
            assert!((surround[i * 6 + 1] - stereo[i * 2 + 1]).abs() < 1e-6);
            assert_eq!(surround[i * 6 + 3], 0.0);
        }
        // 5.1 -> stereo folds without NaN or zeroing L/R.
        let folded = remix_interleaved(&surround, 6, 2).unwrap();
        assert_eq!(folded.len(), 2_000);
        for i in 0..2_000 {
            assert!((folded[i] - stereo[i]).abs() < 1e-5);
        }
    }

    #[test]
    fn parallel_track_routing_is_bit_identical_to_single_worker() {
        let rate = 48_000;
        let frames = 9_600;
        let s0 = tone(frames, 2, 0.4, 220.0, rate);
        let s1 = tone(frames, 2, 0.5, 440.0, rate);
        let s2 = tone(frames, 2, 0.3, 330.0, rate);
        let s3 = tone(frames / 2, 2, 0.25, 550.0, rate);
        let s4 = tone(frames, 2, 0.35, 660.0, rate);
        let s5 = tone(frames, 2, 0.2, 880.0, rate);
        let inputs = vec![
            SourceInput {
                samples: &s0,
                role: Role::Ducked,
                label: "s0".into(),
            },
            SourceInput {
                samples: &s1,
                role: Role::Key,
                label: "s1".into(),
            },
            SourceInput {
                samples: &s2,
                role: Role::Ducked,
                label: "s2".into(),
            },
            SourceInput {
                samples: &s3,
                role: Role::Ducked,
                label: "s3".into(),
            },
            SourceInput {
                samples: &s4,
                role: Role::Ducked,
                label: "s4".into(),
            },
            SourceInput {
                samples: &s5,
                role: Role::Ducked,
                label: "s5".into(),
            },
        ];
        let routes = vec![
            SourceRoute {
                source: 0,
                track: 1,
                monitor: true,
                gain_db: 0.0,
                mute: false,
            },
            SourceRoute {
                source: 1,
                track: 2,
                monitor: true,
                gain_db: -3.0,
                mute: false,
            },
            SourceRoute {
                source: 2,
                track: 3,
                monitor: false,
                gain_db: 1.5,
                mute: false,
            },
            SourceRoute {
                source: 3,
                track: 4,
                monitor: true,
                gain_db: 0.0,
                mute: false,
            },
            SourceRoute {
                source: 4,
                track: 5,
                monitor: false,
                gain_db: -6.0,
                mute: false,
            },
            SourceRoute {
                source: 5,
                track: 6,
                monitor: true,
                gain_db: 0.0,
                mute: true,
            },
        ];
        let seq =
            route_and_duck_with_workers(&inputs, &routes, &settings(), rate, 2, true, 1).unwrap();
        let par =
            route_and_duck_with_workers(&inputs, &routes, &settings(), rate, 2, true, 4).unwrap();
        assert_eq!(seq.tracks.len(), par.tracks.len());
        assert_eq!(seq.track_samples, par.track_samples);
        assert_eq!(seq.monitor, par.monitor);
        assert_eq!(seq.program(), par.program());
        for (a, b) in seq.stats.iter().zip(par.stats.iter()) {
            assert_eq!(a.ducked_frames, b.ducked_frames);
            assert_eq!(a.max_reduction_db, b.max_reduction_db);
        }
    }

    #[test]
    fn routing_supports_more_than_six_tracks_without_hardcoded_ceiling() {
        let rate = 48_000;
        let frames = 4_800;
        let voice = tone(frames, 1, 0.8, 1_000.0, rate);
        let bed = tone(frames, 1, 0.4, 440.0, rate);
        let inputs = vec![
            SourceInput {
                samples: &voice,
                role: Role::Key,
                label: "voice.wav".into(),
            },
            SourceInput {
                samples: &bed,
                role: Role::Ducked,
                label: "bed_track_7.wav".into(),
            },
            SourceInput {
                samples: &bed,
                role: Role::Ducked,
                label: "bed_track_12.wav".into(),
            },
            SourceInput {
                samples: &bed,
                role: Role::Ducked,
                label: "bed_track_64.wav".into(),
            },
        ];
        let custom = DuckSettings {
            max_output_tracks: 64,
            ..settings()
        };
        let routes = vec![route(0, 1), route(1, 7), route(2, 12), route(3, 64)];
        let output = route_and_duck(&inputs, &routes, &custom, rate, 1, true).unwrap();
        let track_numbers: Vec<usize> = output.tracks.iter().map(|t| t.track).collect();
        assert_eq!(track_numbers, vec![1, 7, 12, 64]);
        assert_eq!(output.track_samples.len(), 4);
        assert!(output.stats[1].ducked_frames > 4_000);
        assert!(output.stats[2].ducked_frames > 4_000);
        assert!(output.stats[3].ducked_frames > 4_000);
        assert_eq!(output.stats[3].track, 64);

        // Exceeding the runtime-configured limit is refused with that configured limit.
        let err = route_and_duck(
            &inputs,
            &[route(0, 1), route(1, 7), route(2, 12), route(3, 65)],
            &custom,
            rate,
            1,
            true,
        )
        .unwrap_err();
        assert!(
            err.contains("1..=64"),
            "expected configured limit in error: {err:?}"
        );
    }
}
