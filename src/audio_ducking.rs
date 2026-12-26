//! Broadcast sidechain ducking and per-source audio routing.
//!
//! A voice source (a microphone, a commentary track) drives a sidechain
//! detector that automatically lowers music and desktop sources while the
//! voice is active. Threshold, ratio, duck amount, attack, release and hold
//! are pure numbers the settings registry validates, and the same detector
//! runs block by block inside the live capture mixer, so what the stream
//! hears and what the recorder keeps come from one signal chain.
//!
//! The routing matrix sends every source to one of the six recording output
//! tracks and to the monitoring bus. The module is self-contained pure Rust:
//! it reaches no `crate::` path, spawns no subprocess, and never drops a
//! sample. A source shorter than the program is zero-padded on its own track
//! rather than truncated, a muted source still occupies its frames, and an
//! invalid request is refused with a message naming the field instead of
//! being silently repaired.

use serde_json::{json, Value};

/// The number of recording output tracks a source can be routed to.
pub const MAX_OUTPUT_TRACKS: usize = 6;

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
        }
    }
}

impl DuckSettings {
    /// Read the six ducking fields from a request object, defaulting each
    /// field the request omits, then validate the whole set.
    pub fn from_values(x: &Value) -> Result<Self, String> {
        let base = Self::default();
        let settings = Self {
            threshold_db: number_field(x, "threshold_db", base.threshold_db)?,
            ratio: number_field(x, "ratio", base.ratio)?,
            amount_db: number_field(x, "amount_db", base.amount_db)?,
            attack_ms: number_field(x, "attack_ms", base.attack_ms)?,
            release_ms: number_field(x, "release_ms", base.release_ms)?,
            hold_ms: number_field(x, "hold_ms", base.hold_ms)?,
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
                Err(format!("Invalid audio_ducking {name}: expected a finite number"))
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
    /// Output track, `1..=MAX_OUTPUT_TRACKS`.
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
    /// The output track number, `1..=MAX_OUTPUT_TRACKS`.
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
        let lowest = self.trace.iter().fold(1.0_f64, |acc, g| acc.min(*g)).max(1e-9);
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

/// Validate a routing matrix against the source list and the product bounds.
fn validate_routes(inputs: usize, routes: &[SourceRoute]) -> Result<(), String> {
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
        if route.track < 1 || route.track > MAX_OUTPUT_TRACKS {
            return Err(format!(
                "Invalid audio_ducking route: track {} must be 1..={MAX_OUTPUT_TRACKS}",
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

/// Route every source to its output track and monitor bus, ducking the
/// `ducked` sources by the summed `key` sources when `duck` is set.
///
/// Every source shares one sample rate and channel count. A source shorter
/// than the longest is zero-padded on its own track: no sample is dropped,
/// truncated, or silently resampled. The returned audit names every source,
/// its track, its frames and the reduction the duck applied.
pub fn route_and_duck(
    inputs: &[SourceInput],
    routes: &[SourceRoute],
    settings: &DuckSettings,
    sample_rate: u32,
    channels: usize,
    duck: bool,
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
    validate_routes(inputs.len(), routes)?;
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
            "Invalid audio_ducking duck: at least one source must carry the key role".into()
        );
    }

    let total = frames * channels;
    let mut engine = DuckEngine::new(settings, sample_rate);
    // Ducked copies are made once so the detector can advance on the key
    // before any target is scaled.
    let mut ducked: Vec<Option<Vec<f32>>> = Vec::with_capacity(inputs.len());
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
        for input in inputs {
            ducked.push(if input.role == Role::Ducked {
                let mut copy = input.samples.to_vec();
                engine.apply(&mut copy, channels);
                Some(copy)
            } else {
                None
            });
        }
    }

    // Group the sources by output track so the returned plan is ordered by
    // track number and every track buffer is built exactly once.
    let mut plan: std::collections::BTreeMap<usize, Vec<usize>> = std::collections::BTreeMap::new();
    for route in routes {
        plan.entry(route.track).or_default().push(route.source);
    }
    for sources in plan.values_mut() {
        sources.sort_unstable();
    }

    let mut tracks: Vec<TrackPlan> = Vec::new();
    let mut track_samples: Vec<Vec<f32>> = Vec::new();
    let mut monitor = vec![0.0_f32; total];
    for (track, sources) in &plan {
        let mut buffer = vec![0.0_f32; total];
        for &index in sources {
            let route = routes
                .iter()
                .find(|route| route.source == index)
                .ok_or_else(|| {
                    format!("Invalid audio_ducking route: source {index} is not routed")
                })?;
            let gain = if route.mute {
                0.0
            } else {
                10.0_f64.powf(route.gain_db / 20.0) as f32
            };
            let samples: &[f32] = match ducked.get(index) {
                Some(Some(copy)) => copy,
                _ => &inputs[index].samples,
            };
            let source_frames = frames_per_source[index];
            for i in 0..source_frames * channels {
                buffer[i] += samples[i] * gain;
            }
            if route.monitor && !route.mute {
                for i in 0..source_frames * channels {
                    monitor[i] += samples[i] * gain;
                }
            }
        }
        tracks.push(TrackPlan {
            track: *track,
            sources: sources.clone(),
        });
        track_samples.push(buffer);
    }

    let mut stats = Vec::with_capacity(inputs.len());
    for (index, input) in inputs.iter().enumerate() {
        let route = routes
            .iter()
            .find(|route| route.source == index)
            .ok_or_else(|| {
                format!("Invalid audio_ducking route: source {index} is not routed")
            })?;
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
/// controls and the product bounds, with no file access at all.
pub fn status_report(settings: &DuckSettings) -> Value {
    json!({
        "operation": "audio_ducking",
        "action": "status",
        "max_output_tracks": MAX_OUTPUT_TRACKS,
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
            return Err(format!("audio_ducking: saved default `{key}` cannot be null"));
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
        return Err(format!("audio_ducking: saved default `{field}` cannot be null"));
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
        assert_eq!(MAX_OUTPUT_TRACKS, 6);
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
        }))
        .unwrap();
        assert_eq!(explicit.threshold_db, -30.0);
        assert_eq!(explicit.ratio, 8.0);
        assert_eq!(explicit.amount_db, 12.0);
        assert_eq!(explicit.attack_ms, 5.0);
        assert_eq!(explicit.release_ms, 500.0);
        assert_eq!(explicit.hold_ms, 0.0);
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
        assert!(gain_db > -17.0, "duck went past the ratio command: {gain_db} dB");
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
        assert!(engine.gain_db() > -0.5, "release did not reopen: {}", engine.gain_db());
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
        assert!(second < first, "state did not persist: {first} then {second} dB");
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
            assert!(*sample <= 1.0, "gain exceeded full scale at {index}: {sample}");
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
                assert!((*sample - expected).abs() < 0.01, "tail gain lost at {index}");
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
            assert!((sample - sum).abs() < 1e-6, "program is not the track sum at {index}");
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
        let output = route_and_duck(&inputs, &[route(0, 1), muted], &settings(), rate, 1, false).unwrap();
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
        let output =
            route_and_duck(&inputs, &[route(0, 1), monitored], &settings(), rate, 1, false).unwrap();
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
            assert!((sample - key[index] * half).abs() < 1e-6, "gain not applied at {index}");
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
        let error =
            route_and_duck(&ragged_inputs, &[route(0, 1)], &settings(), rate, 2, false).unwrap_err();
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
        assert!(validate_defaults(&saved).is_ok());
        saved.insert("mystery".into(), json!(1.0));
        assert!(validate_defaults(&saved).unwrap_err().contains("mystery"));

        assert!(validate_default_field("ratio", json!(6.0)).is_ok());
        assert!(validate_default_field("ratio", json!(0.2)).unwrap_err().contains("ratio"));
        assert!(validate_default_field("mystery", json!(1.0)).unwrap_err().contains("mystery"));

        // The live-capture toggle validates as a plain boolean; the offline
        // operation document refuses it because the operation never reads it.
        assert!(validate_default_field("enabled", json!(true)).is_ok());
        assert!(validate_default_field("enabled", json!(false)).is_ok());
        assert!(validate_default_field("enabled", json!("yes")).unwrap_err().contains("enabled"));
        saved.clear();
        saved.insert("enabled".into(), json!(true));
        assert!(validate_defaults(&saved).unwrap_err().contains("enabled"));
    }
}
