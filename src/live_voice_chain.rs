//! The live voice chain: a streaming-safe microphone noise suppressor, a
//! sibilance control and a broadcast loudness stage with a look-ahead
//! limiter, built for podcast, streaming and gaming capture and for the
//! offline conversion of voice recordings.
//!
//! The chain runs in the order a broadcast desk uses: the room noise comes
//! out first, the sibilance is controlled next, the equaliser and the
//! compressor follow, and the loudness ride with its limiter comes last.
//!
//! Everything here is plain arithmetic over samples already in memory. There
//! is no outside program, no thread order and no random state, and the result
//! does not depend on the order the channels arrive in.
//!
//! The suppressor is built for a live microphone. It measures the spectrum in
//! short overlapping frames, holds a running estimate of the noise floor of
//! every band, and takes the noise out with a gain that is smoothed in time
//! and across the bands so the result does not sing. The floor only follows
//! the room while the frame carries no speech, and a band that stands above
//! its own floor keeps part of its level however hard the suppression is
//! set, so a syllable is never cancelled.

use std::collections::VecDeque;
use std::f64::consts::PI;

use serde_json::{Map, Value};

use crate::audio_restoration::{
    interpolation_phases, loudness_of, weighting_filters, Biquad, DeEsserSettings,
    SibilanceControl, LIMITER_GUARD, OVERSAMPLE_HALF, OVERSAMPLE_PHASES, OVERSAMPLE_WIDTH,
};

/// The result of a fallible call in this module.
pub type R<T> = Result<T, String>;

/// The mean square of the analysis window.
///
/// The power of a band is divided by this and by the square of the length of
/// the frame, so the power of a band means the same thing as the power of the
/// samples that came in.
const WINDOW_POWER: f64 = 0.375;

/// The power of the loudest band that still counts as the room.
///
/// A band that is loud on its own carries programme and not the room, so the
/// suppressor never learns such a band as noise and never cancels it. The
/// ceiling is -48 dB, which is ten to the power of the decibels over ten.
const NOISE_CEILING_POWER: f64 = 1.5848931924611136e-5;

/// The trade between the delay the suppressor adds and the detail it keeps.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoiceQuality {
    /// The shortest delay: the frame is 256 samples long.
    LowLatency,
    /// The middle: the frame is 512 samples long.
    Balanced,
    /// The most detail: the frame is 1024 samples long.
    HighQuality,
}

impl VoiceQuality {
    /// The length of the analysis frame, in samples.
    pub fn frame(self) -> usize {
        match self {
            VoiceQuality::LowLatency => 256,
            VoiceQuality::Balanced => 512,
            VoiceQuality::HighQuality => 1024,
        }
    }

    /// The distance between two frames, in samples.
    pub fn hop(self) -> usize {
        self.frame() / 4
    }

    /// The name the professional controls show.
    pub fn label(self) -> &'static str {
        match self {
            VoiceQuality::LowLatency => "Low latency",
            VoiceQuality::Balanced => "Balanced",
            VoiceQuality::HighQuality => "High detail",
        }
    }

    /// The name the settings carry.
    pub fn name(self) -> &'static str {
        match self {
            VoiceQuality::LowLatency => "low_latency",
            VoiceQuality::Balanced => "balanced",
            VoiceQuality::HighQuality => "high_quality",
        }
    }

    /// The quality of a name, if there is one.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "low_latency" | "low" | "fast" => Some(VoiceQuality::LowLatency),
            "balanced" | "medium" | "standard" => Some(VoiceQuality::Balanced),
            "high_quality" | "high" | "detail" => Some(VoiceQuality::HighQuality),
            _ => None,
        }
    }
}

/// The settings of the noise suppressor.
#[derive(Clone, Debug, PartialEq)]
pub struct NoiseSuppressionSettings {
    /// Run the stage.
    pub enabled: bool,
    /// How much of the noise is taken out, from zero to one.
    pub strength: f64,
    /// How fast the noise floor follows a change in the room, from zero to one.
    pub adaptation: f64,
    /// The delay and the detail the suppressor works at.
    pub quality: VoiceQuality,
    /// Keep the bands that carry speech at part of their level.
    pub speech_presence: bool,
}

impl Default for NoiseSuppressionSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            strength: 0.6,
            adaptation: 0.5,
            quality: VoiceQuality::Balanced,
            speech_presence: true,
        }
    }
}

/// The settings of the loudness stage.
#[derive(Clone, Debug, PartialEq)]
pub struct LoudnessSettings {
    /// Run the stage.
    pub enabled: bool,
    /// The loudness the programme is brought to, in loudness units.
    pub target_lufs: f64,
    /// The ceiling the limiter holds, in decibels relative to true peak.
    pub ceiling_dbtp: f64,
    /// How quickly the limiter closes on a peak, in milliseconds.
    pub attack_ms: f64,
    /// How quickly the limiter lets go again, in milliseconds.
    pub release_ms: f64,
    /// How far the limiter looks ahead, in milliseconds.
    pub lookahead_ms: f64,
    /// How quickly the ride follows the target, in milliseconds.
    pub ride_ms: f64,
    /// The largest boost the ride applies, in decibels.
    pub max_boost_db: f64,
    /// The largest cut the ride applies, in decibels.
    pub max_cut_db: f64,
    /// The rendered position of every channel of the live programme, for a
    /// layout no standard channel order covers. Left empty, the published
    /// weights of the channel count are used.
    pub channel_positions: Vec<crate::audio_restoration::LoudnessChannelPosition>,
}

impl Default for LoudnessSettings {
    fn default() -> Self {
        Self {
            enabled: false,
            target_lufs: -16.0,
            ceiling_dbtp: -1.0,
            attack_ms: 0.5,
            release_ms: 120.0,
            lookahead_ms: 5.0,
            ride_ms: 1500.0,
            // A quiet microphone sits some fifteen decibels under the
            // streaming target, so the ride carries that much headroom and
            // still reaches the target a preset is named for.
            max_boost_db: 15.0,
            max_cut_db: 15.0,
            channel_positions: Vec::new(),
        }
    }
}

/// The one-click voice presets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VoicePreset {
    /// The chain is off.
    Off,
    /// A podcast: the voice sits at -16 loudness units.
    Podcast,
    /// A stream or a game: the voice sits at -14 loudness units.
    Streaming,
    /// A broadcast: the voice sits at -23 loudness units.
    Broadcast,
}

impl VoicePreset {
    /// The name the controls show.
    pub fn label(self) -> &'static str {
        match self {
            VoicePreset::Off => "Off",
            VoicePreset::Podcast => "Podcast",
            VoicePreset::Streaming => "Streaming",
            VoicePreset::Broadcast => "Broadcast",
        }
    }

    /// The name the settings carry.
    pub fn name(self) -> &'static str {
        match self {
            VoicePreset::Off => "off",
            VoicePreset::Podcast => "podcast",
            VoicePreset::Streaming => "streaming",
            VoicePreset::Broadcast => "broadcast",
        }
    }

    /// The preset a name stands for, if there is one.
    pub fn from_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "disabled" => Some(VoicePreset::Off),
            "podcast" => Some(VoicePreset::Podcast),
            "streaming" | "gaming" | "stream" => Some(VoicePreset::Streaming),
            "broadcast" => Some(VoicePreset::Broadcast),
            _ => None,
        }
    }

    /// Every preset, in the order the controls show them.
    pub fn all() -> [VoicePreset; 4] {
        [
            VoicePreset::Off,
            VoicePreset::Podcast,
            VoicePreset::Streaming,
            VoicePreset::Broadcast,
        ]
    }

    /// The settings the preset stands for.
    pub fn settings(self) -> VoiceChainSettings {
        let mut settings = VoiceChainSettings {
            preset: self,
            ..VoiceChainSettings::default()
        };
        match self {
            VoicePreset::Off => {}
            VoicePreset::Podcast => {
                settings.noise.enabled = true;
                settings.noise.strength = 0.6;
                settings.noise.adaptation = 0.5;
                settings.noise.quality = VoiceQuality::Balanced;
                settings.de_esser.enabled = true;
                settings.de_esser.split_hz = 5500.0;
                settings.de_esser.threshold_db = -32.0;
                settings.de_esser.range_db = 6.0;
                settings.de_esser.max_reduction_db = 12.0;
                settings.loudness.enabled = true;
                settings.loudness.target_lufs = -16.0;
                settings.loudness.ceiling_dbtp = -1.0;
                settings.loudness.release_ms = 120.0;
                settings.loudness.lookahead_ms = 5.0;
                settings.loudness.ride_ms = 1500.0;
            }
            VoicePreset::Streaming => {
                settings.noise.enabled = true;
                settings.noise.strength = 0.5;
                settings.noise.adaptation = 0.65;
                settings.noise.quality = VoiceQuality::LowLatency;
                settings.de_esser.enabled = true;
                settings.de_esser.split_hz = 6000.0;
                settings.de_esser.threshold_db = -34.0;
                settings.de_esser.range_db = 5.0;
                settings.de_esser.max_reduction_db = 10.0;
                settings.loudness.enabled = true;
                settings.loudness.target_lufs = -14.0;
                settings.loudness.ceiling_dbtp = -1.0;
                settings.loudness.release_ms = 100.0;
                settings.loudness.lookahead_ms = 3.0;
                settings.loudness.ride_ms = 1000.0;
            }
            VoicePreset::Broadcast => {
                settings.noise.enabled = true;
                settings.noise.strength = 0.75;
                settings.noise.adaptation = 0.35;
                settings.noise.quality = VoiceQuality::HighQuality;
                settings.de_esser.enabled = true;
                settings.de_esser.split_hz = 5000.0;
                settings.de_esser.threshold_db = -34.0;
                settings.de_esser.range_db = 7.0;
                settings.de_esser.max_reduction_db = 14.0;
                settings.loudness.enabled = true;
                settings.loudness.target_lufs = -23.0;
                settings.loudness.ceiling_dbtp = -1.0;
                settings.loudness.release_ms = 150.0;
                settings.loudness.lookahead_ms = 5.0;
                settings.loudness.ride_ms = 2500.0;
            }
        }
        settings
    }
}

/// The settings of the whole chain.
#[derive(Clone, Debug, PartialEq)]
pub struct VoiceChainSettings {
    /// The preset the settings came from.
    pub preset: VoicePreset,
    /// The settings of the noise suppressor.
    pub noise: NoiseSuppressionSettings,
    /// The settings of the sibilance control.
    pub de_esser: DeEsserSettings,
    /// The settings of the loudness stage.
    pub loudness: LoudnessSettings,
}

impl Default for VoiceChainSettings {
    fn default() -> Self {
        let mut de_esser = DeEsserSettings::default();
        de_esser.enabled = false;
        Self {
            preset: VoicePreset::Off,
            noise: NoiseSuppressionSettings::default(),
            de_esser,
            loudness: LoudnessSettings::default(),
        }
    }
}

/// The names of the settings the chain takes, without the group they sit in.
///
/// The command line, the served session, the settings registry and the
/// controls all carry the same names, so the chain speaks one language
/// everywhere it is reached from.
pub const FIELD_NAMES: &[&str] = &[
    "voice_preset",
    "voice_suppression_enabled",
    "voice_suppression_strength",
    "voice_suppression_adaptation",
    "voice_suppression_quality",
    "voice_de_esser_enabled",
    "voice_de_esser_split_hz",
    "voice_de_esser_amount_db",
    "voice_loudness_enabled",
    "voice_target_lufs",
    "voice_ceiling_dbtp",
    "voice_limiter_release_ms",
    "voice_limiter_lookahead_ms",
    "voice_suppression_speech_presence",
    "voice_de_esser_threshold_db",
    "voice_de_esser_max_reduction_db",
    "voice_de_esser_quality",
    "voice_de_esser_attack_ms",
    "voice_de_esser_release_ms",
    "voice_de_esser_mix",
    "voice_ride_ms",
    "voice_max_boost_db",
    "voice_max_cut_db",
    "voice_limiter_attack_ms",
    "voice_loudness_channel_positions",
];

/// Read one rendered speaker position from the value a surface carries.
fn channel_position(
    value: &Value,
    index: usize,
) -> R<crate::audio_restoration::LoudnessChannelPosition> {
    let object = value.as_object().ok_or_else(|| {
        format!("voice_loudness_channel_positions entry {index} must be an object")
    })?;
    let angle = |name: &str| -> R<f64> {
        object.get(name).and_then(Value::as_f64).ok_or_else(|| {
            format!("voice_loudness_channel_positions entry {index} needs a {name}")
        })
    };
    let low_frequency_effect = match object.get("low_frequency_effect") {
        None => false,
        Some(Value::Bool(flag)) => *flag,
        Some(other) => {
            return Err(format!(
                "voice_loudness_channel_positions entry {index} low_frequency_effect must be true or false, it is {other}"
            ));
        }
    };
    Ok(crate::audio_restoration::LoudnessChannelPosition {
        azimuth_degrees: angle("azimuth_degrees")?,
        elevation_degrees: angle("elevation_degrees")?,
        low_frequency_effect,
    })
}

/// Read the rendered positions of a live programme from the value a surface
/// carries. An absent or empty value leaves the published weights of the
/// channel count in charge.
fn channel_positions(
    value: Option<&Value>,
) -> R<Vec<crate::audio_restoration::LoudnessChannelPosition>> {
    let Some(value) = value else {
        return Ok(Vec::new());
    };
    let Value::Array(entries) = value else {
        return Err("voice_loudness_channel_positions must be a JSON array".to_string());
    };
    entries
        .iter()
        .enumerate()
        .map(|(index, entry)| channel_position(entry, index))
        .collect()
}

impl VoiceChainSettings {
    fn validate(&self) -> R<()> {
        let de = &self.de_esser;
        let loud = &self.loudness;
        for (name, value) in [
            ("voice_target_lufs", loud.target_lufs),
            ("voice_ceiling_dbtp", loud.ceiling_dbtp),
            ("voice_de_esser_threshold_db", de.threshold_db),
        ] {
            if !(crate::audio_restoration::ABSOLUTE_GATE..=0.0).contains(&value) {
                return Err(format!("{name} must be between -70 and 0 dB"));
            }
        }
        for (name, value) in [
            ("voice_suppression_strength", self.noise.strength),
            ("voice_suppression_adaptation", self.noise.adaptation),
            ("voice_de_esser_mix", de.mix),
        ] {
            if !(0.0..=1.0).contains(&value) {
                return Err(format!("{name} must be between zero and one"));
            }
        }
        for (name, value) in [
            ("voice_de_esser_split_hz", de.split_hz),
            ("voice_de_esser_attack_ms", de.attack_ms),
            ("voice_de_esser_release_ms", de.release_ms),
            ("voice_ride_ms", loud.ride_ms),
            ("voice_limiter_attack_ms", loud.attack_ms),
            ("voice_limiter_release_ms", loud.release_ms),
        ] {
            if !value.is_finite() || value <= 0.0 {
                return Err(format!("{name} must be finite and positive"));
            }
        }
        for (name, value) in [
            ("voice_limiter_lookahead_ms", loud.lookahead_ms),
            ("voice_max_boost_db", loud.max_boost_db),
            ("voice_max_cut_db", loud.max_cut_db),
            ("voice_de_esser_amount_db", de.range_db),
            ("voice_de_esser_max_reduction_db", de.max_reduction_db),
            ("voice_de_esser_quality", de.quality),
        ] {
            if !value.is_finite() || value < 0.0 {
                return Err(format!("{name} must be finite and non-negative"));
            }
        }
        // Match speaker_measurement_weights: a full turn spans ±180° and
        // listener-centred elevation runs from the lower to upper pole (±90°).
        for (index, position) in loud.channel_positions.iter().enumerate() {
            if !position.azimuth_degrees.is_finite()
                || !(-180.0..=180.0).contains(&position.azimuth_degrees)
            {
                return Err(format!(
                    "voice_loudness_channel_positions entry {index} azimuth must be between -180 and 180 degrees"
                ));
            }
            if !position.elevation_degrees.is_finite()
                || !(-90.0..=90.0).contains(&position.elevation_degrees)
            {
                return Err(format!(
                    "voice_loudness_channel_positions entry {index} elevation must be between -90 and 90 degrees"
                ));
            }
        }
        Ok(())
    }

    /// Compute the exact frame delay without constructing a processor.
    pub fn latency_frames(&self, rate: u32, channels: usize) -> R<usize> {
        self.validate()?;
        if rate == 0 || channels == 0 {
            return Err("The voice chain needs a positive sample rate and channel count".into());
        }
        if self.de_esser.enabled && self.de_esser.split_hz >= f64::from(rate) / 2.0 {
            return Err(format!(
                "voice_de_esser_split_hz must be below half the sample rate ({rate} Hz)"
            ));
        }
        let front = if self.noise.enabled {
            self.noise.quality.frame()
        } else {
            0
        };
        if !self.loudness.enabled {
            return Ok(front);
        }
        let requested = (self.loudness.lookahead_ms / 1000.0 * f64::from(rate)).round() as usize;
        let delay = requested
            .max(OVERSAMPLE_HALF)
            .checked_add(OVERSAMPLE_HALF + front)
            .ok_or("Voice limiter delay exceeds addressable memory")?;
        // Delay line, sliding peak values and candidates, and the drain buffer.
        let bytes = delay
            .checked_mul(channels)
            .and_then(|n| n.checked_mul(4 * size_of::<f64>()))
            .ok_or("Voice limiter delay exceeds addressable memory")?;
        if bytes as u64 > crate::memory_budget::shared_system_policy().system_ceiling() {
            return Err("Voice limiter delay exceeds the selected memory budget".into());
        }
        Ok(delay)
    }

    /// The settings of a preset.
    pub fn from_preset(preset: VoicePreset) -> Self {
        preset.settings()
    }

    /// Whether the chain does anything at all.
    pub fn active(&self) -> bool {
        self.noise.enabled || self.de_esser.enabled || self.loudness.enabled
    }

    /// The settings the preset chooses and the values that override them.
    ///
    /// The preset is the base and every value that is present overrides the
    /// part of the preset it belongs to. The stage switches are the user's
    /// own, so a preset turns the stages on and the user may turn one of
    /// them off again.
    pub fn from_values(values: &Map<String, Value>) -> R<Self> {
        let preset = match values.get("voice_preset") {
            Some(Value::String(name)) => VoicePreset::from_name(name)
                .ok_or_else(|| format!("Unknown voice preset {name:?}"))?,
            None => VoicePreset::Off,
            Some(other) => return Err(format!("The voice preset must be a name, it is {other}")),
        };
        let mut settings = preset.settings();
        if let Some(value) = values.get("voice_suppression_enabled") {
            settings.noise.enabled = value.as_bool().ok_or_else(|| {
                "The voice noise suppression switch must be true or false".to_string()
            })?;
        }
        if let Some(value) = values.get("voice_suppression_strength") {
            settings.noise.strength = fraction(value, "voice noise suppression strength")?;
        }
        if let Some(value) = values.get("voice_suppression_adaptation") {
            settings.noise.adaptation = fraction(value, "voice noise floor adaptation")?;
        }
        if let Some(value) = values.get("voice_suppression_quality") {
            let name = value
                .as_str()
                .ok_or_else(|| "The voice suppression quality must be a name".to_string())?;
            settings.noise.quality = VoiceQuality::from_name(name)
                .ok_or_else(|| format!("Unknown voice suppression quality {name:?}"))?;
        }
        if let Some(value) = values.get("voice_de_esser_enabled") {
            settings.de_esser.enabled = value
                .as_bool()
                .ok_or_else(|| "The voice de-esser switch must be true or false".to_string())?;
        }
        if let Some(value) = values.get("voice_de_esser_split_hz") {
            let split_hz = value
                .as_f64()
                .ok_or_else(|| "The voice de-esser split frequency must be a number".to_string())?;
            if split_hz <= 0.0 {
                return Err("The voice de-esser split frequency must be above zero".into());
            }
            settings.de_esser.split_hz = split_hz;
        }
        if let Some(value) = values.get("voice_de_esser_amount_db") {
            let amount = value
                .as_f64()
                .ok_or_else(|| "The voice de-esser amount must be a number".to_string())?;
            if amount < 0.0 {
                return Err("The voice de-esser amount must not be below zero".into());
            }
            settings.de_esser.range_db = amount;
            settings.de_esser.max_reduction_db = amount * 2.0;
        }
        if let Some(value) = values.get("voice_loudness_enabled") {
            settings.loudness.enabled = value.as_bool().ok_or_else(|| {
                "The voice loudness ride switch must be true or false".to_string()
            })?;
        }
        if let Some(value) = values.get("voice_target_lufs") {
            settings.loudness.target_lufs = value
                .as_f64()
                .ok_or_else(|| "The voice loudness target must be a number".to_string())?;
        }
        if let Some(value) = values.get("voice_ceiling_dbtp") {
            settings.loudness.ceiling_dbtp = value
                .as_f64()
                .ok_or_else(|| "The voice true-peak ceiling must be a number".to_string())?;
        }
        if let Some(value) = values.get("voice_limiter_release_ms") {
            settings.loudness.release_ms = value
                .as_f64()
                .ok_or_else(|| "The voice limiter release must be a number".to_string())?;
            if settings.loudness.release_ms <= 0.0 {
                return Err("The voice limiter release must be above zero".into());
            }
        }
        if let Some(value) = values.get("voice_limiter_lookahead_ms") {
            settings.loudness.lookahead_ms = value
                .as_f64()
                .ok_or_else(|| "The voice limiter look-ahead must be a number".to_string())?;
            if settings.loudness.lookahead_ms < 0.0 {
                return Err("The voice limiter look-ahead must not be below zero".into());
            }
        }
        if let Some(value) = values.get("voice_suppression_speech_presence") {
            settings.noise.speech_presence = value
                .as_bool()
                .ok_or("Invalid voice_suppression_speech_presence")?;
        }
        if let Some(value) = values.get("voice_de_esser_threshold_db") {
            settings.de_esser.threshold_db = value
                .as_f64()
                .ok_or("Invalid voice_de_esser_threshold_db")?;
        }
        if let Some(value) = values.get("voice_de_esser_max_reduction_db") {
            settings.de_esser.max_reduction_db = value
                .as_f64()
                .ok_or("Invalid voice_de_esser_max_reduction_db")?;
        }
        if let Some(value) = values.get("voice_de_esser_quality") {
            settings.de_esser.quality = value.as_f64().ok_or("Invalid voice_de_esser_quality")?;
        }
        if let Some(value) = values.get("voice_de_esser_attack_ms") {
            settings.de_esser.attack_ms =
                value.as_f64().ok_or("Invalid voice_de_esser_attack_ms")?;
        }
        if let Some(value) = values.get("voice_de_esser_release_ms") {
            settings.de_esser.release_ms =
                value.as_f64().ok_or("Invalid voice_de_esser_release_ms")?;
        }
        if let Some(value) = values.get("voice_de_esser_mix") {
            settings.de_esser.mix = value.as_f64().ok_or("Invalid voice_de_esser_mix")?;
        }
        if let Some(value) = values.get("voice_ride_ms") {
            settings.loudness.ride_ms = value.as_f64().ok_or("Invalid voice_ride_ms")?;
        }
        if let Some(value) = values.get("voice_max_boost_db") {
            settings.loudness.max_boost_db = value.as_f64().ok_or("Invalid voice_max_boost_db")?;
        }
        if let Some(value) = values.get("voice_max_cut_db") {
            settings.loudness.max_cut_db = value.as_f64().ok_or("Invalid voice_max_cut_db")?;
        }
        if let Some(value) = values.get("voice_limiter_attack_ms") {
            settings.loudness.attack_ms =
                value.as_f64().ok_or("Invalid voice_limiter_attack_ms")?;
        }
        if let Some(value) = values.get("voice_loudness_channel_positions") {
            settings.loudness.channel_positions = channel_positions(Some(value))?;
        }
        settings.validate()?;
        Ok(settings)
    }

    /// The settings as the values the surfaces carry.
    pub fn to_values(&self) -> Map<String, Value> {
        let mut values = Map::new();
        values.insert(
            "voice_preset".into(),
            Value::String(self.preset.name().to_string()),
        );
        values.insert(
            "voice_suppression_enabled".into(),
            Value::Bool(self.noise.enabled),
        );
        values.insert(
            "voice_suppression_strength".into(),
            number_value(self.noise.strength),
        );
        values.insert(
            "voice_suppression_adaptation".into(),
            number_value(self.noise.adaptation),
        );
        values.insert(
            "voice_suppression_quality".into(),
            Value::String(self.noise.quality.name().to_string()),
        );
        values.insert(
            "voice_de_esser_enabled".into(),
            Value::Bool(self.de_esser.enabled),
        );
        values.insert(
            "voice_de_esser_split_hz".into(),
            number_value(self.de_esser.split_hz),
        );
        values.insert(
            "voice_de_esser_amount_db".into(),
            number_value(self.de_esser.range_db),
        );
        values.insert(
            "voice_loudness_enabled".into(),
            Value::Bool(self.loudness.enabled),
        );
        values.insert(
            "voice_target_lufs".into(),
            number_value(self.loudness.target_lufs),
        );
        values.insert(
            "voice_ceiling_dbtp".into(),
            number_value(self.loudness.ceiling_dbtp),
        );
        values.insert(
            "voice_limiter_release_ms".into(),
            number_value(self.loudness.release_ms),
        );
        values.insert(
            "voice_limiter_lookahead_ms".into(),
            number_value(self.loudness.lookahead_ms),
        );
        values.insert(
            "voice_suppression_speech_presence".into(),
            Value::Bool(self.noise.speech_presence),
        );
        values.insert(
            "voice_de_esser_threshold_db".into(),
            number_value(self.de_esser.threshold_db),
        );
        values.insert(
            "voice_de_esser_max_reduction_db".into(),
            number_value(self.de_esser.max_reduction_db),
        );
        values.insert(
            "voice_de_esser_quality".into(),
            number_value(self.de_esser.quality),
        );
        values.insert(
            "voice_de_esser_attack_ms".into(),
            number_value(self.de_esser.attack_ms),
        );
        values.insert(
            "voice_de_esser_release_ms".into(),
            number_value(self.de_esser.release_ms),
        );
        values.insert("voice_de_esser_mix".into(), number_value(self.de_esser.mix));
        values.insert("voice_ride_ms".into(), number_value(self.loudness.ride_ms));
        values.insert(
            "voice_max_boost_db".into(),
            number_value(self.loudness.max_boost_db),
        );
        values.insert(
            "voice_max_cut_db".into(),
            number_value(self.loudness.max_cut_db),
        );
        values.insert(
            "voice_limiter_attack_ms".into(),
            number_value(self.loudness.attack_ms),
        );
        values.insert(
            "voice_loudness_channel_positions".into(),
            Value::Array(
                self.loudness
                    .channel_positions
                    .iter()
                    .map(|position| {
                        let mut entry = Map::new();
                        entry.insert(
                            "azimuth_degrees".into(),
                            number_value(position.azimuth_degrees),
                        );
                        entry.insert(
                            "elevation_degrees".into(),
                            number_value(position.elevation_degrees),
                        );
                        entry.insert(
                            "low_frequency_effect".into(),
                            Value::Bool(position.low_frequency_effect),
                        );
                        Value::Object(entry)
                    })
                    .collect(),
            ),
        );
        values
    }

    /// The settings the registry carries.
    ///
    /// The preset is the base. Every voice setting the user has chosen over
    /// it wins, and a setting the user has never touched keeps the value the
    /// preset chose.
    pub fn from_registry(registry: &crate::settings_registry::SettingsRegistry) -> Self {
        use crate::settings_registry::Origin;
        let preset = registry
            .get_text("audio.voice_preset")
            .ok()
            .and_then(|name| VoicePreset::from_name(&name))
            .unwrap_or(VoicePreset::Off);
        let mut settings = preset.settings();
        // A setting the user has chosen is applied over the preset. A setting
        // that still carries a built-in value is left to the preset, so a
        // preset is not flattened by a value nobody touched.
        let chosen = |key: &str| -> Option<crate::settings_registry::SettingValue> {
            let (value, origin) = registry.get_with_origin(key).ok()?;
            let chosen = matches!(
                origin,
                Origin::Profile
                    | Origin::DeterministicRecommendation
                    | Origin::UserOverride
                    | Origin::CliOrServeSession
            );
            chosen.then_some(value)
        };
        if let Some(value) = chosen("audio.voice_suppression_enabled") {
            if let Some(on) = value.as_bool() {
                settings.noise.enabled = on;
            }
        }
        if let Some(value) = chosen("audio.voice_suppression_strength") {
            if let Some(strength) = value.as_float() {
                settings.noise.strength = strength;
            }
        }
        if let Some(value) = chosen("audio.voice_suppression_adaptation") {
            if let Some(adaptation) = value.as_float() {
                settings.noise.adaptation = adaptation;
            }
        }
        if let Some(value) = chosen("audio.voice_suppression_quality") {
            if let Some(name) = value.as_text() {
                if let Some(quality) = VoiceQuality::from_name(name) {
                    settings.noise.quality = quality;
                }
            }
        }
        if let Some(value) = chosen("audio.voice_de_esser_enabled") {
            if let Some(on) = value.as_bool() {
                settings.de_esser.enabled = on;
            }
        }
        if let Some(value) = chosen("audio.voice_de_esser_split_hz") {
            if let Some(split_hz) = value.as_float() {
                settings.de_esser.split_hz = split_hz;
            }
        }
        if let Some(value) = chosen("audio.voice_de_esser_amount_db") {
            if let Some(amount) = value.as_float() {
                settings.de_esser.range_db = amount;
                settings.de_esser.max_reduction_db = amount * 2.0;
            }
        }
        if let Some(value) = chosen("audio.voice_loudness_enabled") {
            if let Some(on) = value.as_bool() {
                settings.loudness.enabled = on;
            }
        }
        if let Some(value) = chosen("audio.voice_target_lufs") {
            if let Some(target) = value.as_float() {
                settings.loudness.target_lufs = target;
            }
        }
        if let Some(value) = chosen("audio.voice_ceiling_dbtp") {
            if let Some(ceiling) = value.as_float() {
                settings.loudness.ceiling_dbtp = ceiling;
            }
        }
        if let Some(value) = chosen("audio.voice_limiter_release_ms") {
            if let Some(release) = value.as_float() {
                settings.loudness.release_ms = release;
            }
        }
        if let Some(value) = chosen("audio.voice_limiter_lookahead_ms") {
            if let Some(lookahead) = value.as_float() {
                settings.loudness.lookahead_ms = lookahead;
            }
        }
        if let Some(v) =
            chosen("audio.voice_suppression_speech_presence").and_then(|value| value.as_bool())
        {
            settings.noise.speech_presence = v;
        }
        if let Some(v) =
            chosen("audio.voice_de_esser_threshold_db").and_then(|value| value.as_float())
        {
            settings.de_esser.threshold_db = v;
        }
        if let Some(v) =
            chosen("audio.voice_de_esser_max_reduction_db").and_then(|value| value.as_float())
        {
            settings.de_esser.max_reduction_db = v;
        }
        if let Some(v) = chosen("audio.voice_de_esser_quality").and_then(|value| value.as_float()) {
            settings.de_esser.quality = v;
        }
        if let Some(v) = chosen("audio.voice_de_esser_attack_ms").and_then(|value| value.as_float())
        {
            settings.de_esser.attack_ms = v;
        }
        if let Some(v) =
            chosen("audio.voice_de_esser_release_ms").and_then(|value| value.as_float())
        {
            settings.de_esser.release_ms = v;
        }
        if let Some(v) = chosen("audio.voice_de_esser_mix").and_then(|value| value.as_float()) {
            settings.de_esser.mix = v;
        }
        if let Some(v) = chosen("audio.voice_ride_ms").and_then(|value| value.as_float()) {
            settings.loudness.ride_ms = v;
        }
        if let Some(v) = chosen("audio.voice_max_boost_db").and_then(|value| value.as_float()) {
            settings.loudness.max_boost_db = v;
        }
        if let Some(v) = chosen("audio.voice_max_cut_db").and_then(|value| value.as_float()) {
            settings.loudness.max_cut_db = v;
        }
        if let Some(v) = chosen("audio.voice_limiter_attack_ms").and_then(|value| value.as_float())
        {
            settings.loudness.attack_ms = v;
        }
        if let Some(value) = chosen("audio.voice_loudness_channel_positions") {
            // The registry rule has already checked this value; a profile
            // written by an older build falls back to the preset rather than
            // refusing the rest of the chain.
            if let Some(text) = value.as_text().filter(|text| !text.trim().is_empty()) {
                if let Ok(parsed) = serde_json::from_str::<Value>(text) {
                    if let Ok(positions) = channel_positions(Some(&parsed)) {
                        settings.loudness.channel_positions = positions;
                    }
                }
            }
        }
        settings
    }
}

/// A number as the surfaces carry it.
fn number_value(value: f64) -> Value {
    if value.fract() == 0.0 && value.abs() < 1.0e15 {
        Value::from(value as i64)
    } else {
        Value::from(value)
    }
}

/// A number between zero and one.
fn fraction(value: &Value, name: &str) -> R<f64> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("The {name} must be a number"))?;
    if !(0.0..=1.0).contains(&number) {
        return Err(format!("The {name} must be between zero and one"));
    }
    Ok(number)
}

/// What the chain measured while it ran.
#[derive(Clone, Debug, Default)]
pub struct VoiceChainReport {
    /// The level of the noise floor the suppressor holds, in decibels below
    /// full scale.
    pub noise_floor_db: f64,
    /// The reduction the suppressor is holding, in decibels.
    pub noise_reduction_db: f64,
    /// The loudness of the last four tenths of a second, in loudness units.
    pub momentary_lufs: f64,
    /// The loudness of the last three seconds, in loudness units.
    pub short_term_lufs: f64,
    /// The gain the loudness ride is holding, in decibels.
    pub ride_db: f64,
    /// The gain the limiter is holding, in decibels.
    pub limiter_db: f64,
    /// The loudest true peak of the programme as it leaves the chain, in
    /// decibels relative to full scale.
    pub true_peak_dbtp: f64,
    /// The loudest true peak the limiter had to hold down, in decibels
    /// relative to full scale.
    pub limiter_peak_dbtp: f64,
    /// The reduction the sibilance control is holding, in decibels.
    pub sibilance_db: f64,
}

/// The transform of the suppressor, in the complex plane.
///
/// The transform is the ordinary radix-two decomposition: the samples are
/// permuted into bit-reversed order, then the butterflies of each stage are
/// worked through. The inverse transform is the same walk with the sign of
/// the rotation turned round and the result scaled back.
fn transform(re: &mut [f64], im: &mut [f64], inverse: bool) {
    let n = re.len();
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
    let angle = if inverse { 1.0 } else { -1.0 } * 2.0 * PI / n as f64;
    let mut len = 2usize;
    while len <= n {
        let step = angle * n as f64 / len as f64;
        let (step_re, step_im) = (step.cos(), step.sin());
        let mut base = 0usize;
        while base < n {
            let mut factor_re = 1.0f64;
            let mut factor_im = 0.0f64;
            for offset in 0..len / 2 {
                let even = base + offset;
                let odd = even + len / 2;
                let (xr, xi) = (re[even], im[even]);
                let (yr, yi) = (re[odd], im[odd]);
                let (tr, ti) = (
                    yr * factor_re - yi * factor_im,
                    yr * factor_im + yi * factor_re,
                );
                re[even] = xr + tr;
                im[even] = xi + ti;
                re[odd] = xr - tr;
                im[odd] = xi - ti;
                let next = factor_re * step_re - factor_im * step_im;
                factor_im = factor_re * step_im + factor_im * step_re;
                factor_re = next;
            }
            base += len;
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

/// The largest value in a moving window of recent values.
///
/// The window keeps the values that are larger than every value behind them,
/// so the largest of the window is always at the front and the window costs
/// one step per value.
struct PeakWindow {
    /// The values in the window, oldest first.
    values: VecDeque<f64>,
    /// The candidates, oldest first, each larger than the one behind it.
    candidates: VecDeque<f64>,
    /// How many values the window holds.
    capacity: usize,
}

impl PeakWindow {
    /// A window that holds the given number of values.
    fn new(capacity: usize) -> R<Self> {
        let mut values = VecDeque::new();
        let mut candidates = VecDeque::new();
        values
            .try_reserve_exact(capacity + 1)
            .map_err(|e| e.to_string())?;
        candidates
            .try_reserve_exact(capacity)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            values,
            candidates,
            capacity,
        })
    }

    /// Add a value and drop the ones that fall out of the window.
    fn push(&mut self, value: f64) {
        self.values.push_back(value);
        if self.values.len() > self.capacity {
            let oldest = self.values.pop_front().unwrap_or(0.0);
            // The value that left the window is the oldest, so it can only be
            // the front of the candidates.
            if self
                .candidates
                .front()
                .is_some_and(|front| *front == oldest)
            {
                // The front candidate is the oldest of the candidates and the
                // oldest value left the window, so it goes with it.
                self.candidates.pop_front();
            }
        }
        while self.candidates.back().is_some_and(|back| *back < value) {
            self.candidates.pop_back();
        }
        self.candidates.push_back(value);
    }

    /// The largest value in the window.
    fn maximum(&self) -> f64 {
        self.candidates.front().copied().unwrap_or(0.0)
    }
}

/// The state of the noise suppressor for one channel.
struct SuppressorChannel {
    /// The analysis and the synthesis window.
    window: Vec<f64>,
    /// The most recent input samples, oldest first.
    history: VecDeque<f64>,
    /// The content of the frames that are finished and are waiting to be let
    /// out.
    ready: VecDeque<f64>,
    /// The overlap-add tail of the frames already analysed.
    overlap: Vec<f64>,
    /// The sum of the synthesis windows that landed in the tail.
    overlap_norm: Vec<f64>,
    /// The power of the noise floor in every band, in the scale of the
    /// samples that came in.
    floor: Vec<f64>,
    /// Whether the channel has measured a frame yet.
    started: bool,
    /// The smoothed gain in every band, in decibels.
    gain_db: Vec<f64>,
    /// The reduction the smoothed gains hold, in decibels.
    depth_db: f64,
    /// The transform buffers.
    re: Vec<f64>,
    im: Vec<f64>,
    /// The magnitudes of the frame being analysed.
    magnitude: Vec<f64>,
    /// The powers of the frame being analysed.
    power: Vec<f64>,
    /// The gains of the frame being analysed.
    gain: Vec<f64>,
}

impl SuppressorChannel {
    /// A suppressor for a frame of the given length.
    fn new(frame: usize) -> Self {
        let bins = frame / 2 + 1;
        let window: Vec<f64> = (0..frame)
            .map(|index| 0.5 * (1.0 - (2.0 * PI * index as f64 / frame as f64).cos()))
            .collect();
        Self {
            window,
            history: VecDeque::with_capacity(frame),
            ready: VecDeque::with_capacity(frame),
            overlap: vec![0.0; frame],
            overlap_norm: vec![0.0; frame],
            floor: vec![0.0; bins],
            started: false,
            gain_db: vec![0.0; bins],
            depth_db: 0.0,
            re: vec![0.0; frame],
            im: vec![0.0; frame],
            magnitude: vec![0.0; bins],
            power: vec![0.0; bins],
            gain: vec![0.0; bins],
        }
    }

    /// Take a sample into the history of the channel.
    ///
    /// The history holds the length of the frame, so the oldest sample goes
    /// out as the newest one comes in.
    fn push(&mut self, sample: f64) {
        self.history.push_back(sample);
        while self.history.len() > self.window.len() {
            self.history.pop_front();
        }
    }

    /// Take the content that is ready out.
    fn pop_ready(&mut self) -> f64 {
        self.ready.pop_front().unwrap_or(0.0)
    }

    /// Analyse the frame that is in the history and write the gain of every
    /// band into the gain buffer.
    ///
    /// The frame is only measured once it is full. A frame that is padded
    /// with silence says nothing about the room, so the floor is left alone
    /// and the band is let through untouched until the stage has heard a
    /// whole frame of the source.
    fn analyse(&mut self, settings: &NoiseSuppressionSettings, bins: usize, full: bool) {
        let frame = self.re.len();
        let available = self.history.len().min(frame);
        let missing = frame - available;
        for index in 0..frame {
            let sample = if index < missing {
                0.0
            } else {
                self.history[index - missing]
            };
            self.re[index] = sample * self.window[index];
            self.im[index] = 0.0;
        }
        transform(&mut self.re, &mut self.im, false);
        // The power of every band is put into the scale of the samples that
        // came in, so the level of the floor and the level of the programme
        // can be read against the level of the samples themselves.
        let scale = 1.0 / (WINDOW_POWER * (frame * frame) as f64);
        for bin in 0..bins {
            let re = self.re[bin];
            let im = self.im[bin];
            self.magnitude[bin] = (re * re + im * im).sqrt();
            self.power[bin] = self.magnitude[bin] * self.magnitude[bin] * scale;
        }

        if !full {
            // The stage has not heard a whole frame yet, so nothing is known
            // about the room and the frame is let through as it came in.
            for bin in 0..bins {
                self.gain[bin] = 1.0;
            }
            self.apply_gains(bins, frame);
            return;
        }

        if !self.started {
            // The first frame the channel measures sets the floor, so a room
            // that is already noisy when the chain starts is measured from the
            // start and not after the first second.
            for bin in 0..bins {
                self.floor[bin] = self.power[bin];
            }
            self.started = true;
        }

        // The floor of a band is the level of the room in that band. It comes
        // down quickly when the room gets quieter and it comes up slowly, and
        // it only comes up while the band holds nothing but the room: a band
        // that stands above its own floor carries something that came and
        // went, and that is never learned as noise.
        let follow_down = 0.60 * settings.adaptation;
        let follow_up = 0.10 * settings.adaptation;
        for bin in 0..bins {
            let power = self.power[bin];
            let floor = self.floor[bin];
            let above = 10.0 * (power / floor.max(1e-20)).log10();
            let room = above < 6.0;
            if settings.adaptation == 0.0 {
                continue;
            } else if floor <= 1e-20 {
                // The band has never carried anything, so the floor is where
                // the band is now.
                self.floor[bin] = power;
            } else if power < floor {
                self.floor[bin] += follow_down * (power - floor);
            } else if room {
                self.floor[bin] += follow_up * (power - floor);
            }
        }
        // A band that is loud on its own carries programme and not the room,
        // so the floor of such a band is held at the ceiling and the band is
        // never taken for noise.
        for bin in 0..bins {
            self.floor[bin] = self.floor[bin].min(NOISE_CEILING_POWER);
        }

        // The gain that takes the noise out of every band.
        let strength = settings.strength.clamp(0.0, 1.0);
        let over = 1.0 + 1.5 * strength;
        let floor_gain = 10f64.powf(-24.0 * strength / 20.0);
        for bin in 0..bins {
            let power = self.power[bin];
            let magnitude = self.magnitude[bin] * scale.sqrt();
            let noise = self.floor[bin].max(1e-20).sqrt();
            let raw = if magnitude > 1e-9 {
                ((magnitude - over * noise) / magnitude).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let mut gain = raw.max(floor_gain);
            if settings.speech_presence {
                // A band that stands above its own floor carries something
                // that came and went, which is what speech is. It keeps part
                // of its level however hard the suppressor is set.
                let above_floor = 10.0 * (power / self.floor[bin].max(1e-20)).log10();
                let keep = ((above_floor - 6.0) / 9.0).clamp(0.0, 1.0);
                gain += (1.0 - gain) * keep;
            }
            self.gain[bin] = gain;
        }

        // The gain is smoothed in time so the bands do not flutter, and then
        // across the bands so a narrow band never stands on its own. The
        // smoothing across the bands takes the middle of the three, so a band
        // that stands above its neighbours keeps the level it was given and a
        // band that dips below them does not sing on its own.
        for bin in 0..bins {
            let target_db = 20.0 * self.gain[bin].max(1e-6).log10();
            let held = self.gain_db[bin];
            let coefficient = if target_db < held { 0.5 } else { 0.12 };
            self.gain_db[bin] = held + coefficient * (target_db - held);
        }
        self.gain.copy_from_slice(&self.gain_db);
        let smoothed = &self.gain;
        for bin in 0..bins {
            let previous = smoothed[bin.saturating_sub(1)];
            let middle = smoothed[bin];
            let next = smoothed[(bin + 1).min(bins - 1)];
            let lowest = previous.min(middle).min(next);
            let highest = previous.max(middle).max(next);
            self.gain_db[bin] = previous + middle + next - lowest - highest;
        }
        for bin in 0..bins {
            self.gain[bin] = 10f64.powf(self.gain_db[bin] / 20.0);
        }
        // The reduction the smoothed gains hold, which is what the chain
        // reports the suppressor is doing.
        let mut total = 0.0f64;
        for value in &self.gain_db {
            total += *value;
        }
        self.depth_db = -(total / bins as f64);

        // The gain is put on the spectrum and the frame is turned back into
        // samples.
        self.apply_gains(bins, frame);
    }

    /// Put the gain of every band on the spectrum and turn the frame back
    /// into samples.
    ///
    /// The bins above the half of the spectrum are the mirror of the bins
    /// below it.
    fn apply_gains(&mut self, bins: usize, frame: usize) {
        for bin in 0..bins {
            let gain = self.gain[bin];
            self.re[bin] *= gain;
            self.im[bin] *= gain;
        }
        for bin in (bins..frame).rev() {
            self.re[bin] = self.re[frame - bin];
            self.im[bin] = -self.im[frame - bin];
        }
        transform(&mut self.re, &mut self.im, true);
    }

    /// Write the analysed frame into the overlap-add tail and take the
    /// samples that are finished out of it.
    fn collect(&mut self, hop: usize, full: bool) {
        let frame = self.re.len();
        for index in 0..frame {
            let windowed = self.re[index] * self.window[index];
            self.overlap[index] += windowed;
            self.overlap_norm[index] += self.window[index] * self.window[index];
        }
        for index in 0..hop {
            let norm = self.overlap_norm[index];
            let value = if norm > 1e-9 {
                self.overlap[index] / norm
            } else {
                0.0
            };
            if full {
                self.ready.push_back(value);
            }
            self.overlap[index] = 0.0;
            self.overlap_norm[index] = 0.0;
        }
        self.overlap.drain(..hop);
        self.overlap.extend(std::iter::repeat(0.0).take(hop));
        self.overlap_norm.drain(..hop);
        self.overlap_norm.extend(std::iter::repeat(0.0).take(hop));
    }
}

/// The noise suppressor over one source.
///
/// The suppressor holds the state of every channel of the source: the frames
/// it has measured, the floor it has learned and the gains it is holding.
struct NoiseSuppressor {
    /// The channels of the source.
    channels: Vec<SuppressorChannel>,
    /// The length of the analysis frame.
    frame: usize,
    /// The distance between two frames.
    hop: usize,
    /// How many samples the source has given the stage.
    position: u64,
    /// The gain that has been applied to every band of the last frame.
    depth_db: f64,
}

impl NoiseSuppressor {
    /// A suppressor for a source of the given channel count.
    fn new(channels: usize, quality: VoiceQuality) -> Self {
        let frame = quality.frame();
        Self {
            channels: (0..channels)
                .map(|_| SuppressorChannel::new(frame))
                .collect(),
            frame,
            hop: quality.hop(),
            position: 0,
            depth_db: 0.0,
        }
    }

    /// The delay the suppressor adds, in samples.
    fn latency(&self) -> usize {
        self.frame
    }

    /// The level of the noise floor the suppressor holds, in decibels below
    /// full scale.
    fn floor_db(&self) -> f64 {
        // The floor of a band is the level of the room in that band, so the
        // level of the room is the sum of the floors of the bands.
        let mut total = 0.0f64;
        for channel in &self.channels {
            let mut power = 0.0f64;
            for value in &channel.floor {
                power += *value;
            }
            total += power;
        }
        let mean = total / self.channels.len().max(1) as f64;
        10.0 * mean.max(1e-20).log10()
    }

    /// The reduction the suppressor is holding, in decibels.
    fn depth_db(&self) -> f64 {
        self.depth_db
    }

    /// Take the noise out of the samples of the source.
    ///
    /// The samples are interleaved. The frame that is analysed ends with the
    /// newest sample, so the stage never looks at a sample it has not been
    /// given. The content of a frame is only finished once every frame that
    /// covers it has been analysed, which is the length of the frame after
    /// the sample it belongs to: the stage holds the length of its frame and
    /// lets the content out at the same place in the stream every time, so
    /// the pieces of a capture join up without a step between them.
    fn process(
        &mut self,
        samples: &mut [f64],
        channels: usize,
        settings: &NoiseSuppressionSettings,
    ) {
        if samples.is_empty() || channels == 0 {
            return;
        }
        let frames = samples.len() / channels;
        let bins = self.frame / 2 + 1;
        let hop = self.hop;
        let frame = self.frame;
        for frame_index in 0..frames {
            for channel_index in 0..channels {
                let sample = samples[frame_index * channels + channel_index];
                self.channels[channel_index].push(sample);
            }
            self.position += 1;
            // The frame that ends here is analysed, and the content it
            // finishes is held until it is let out.
            if self.position % hop as u64 == 0 {
                // The frame is only full once the stage has heard a whole
                // frame of the source, and the floor is only learned from a
                // full frame: a frame that is padded with silence says
                // nothing about the room.
                let full = self.position >= frame as u64;
                for channel_index in 0..channels {
                    let channel = &mut self.channels[channel_index];
                    channel.analyse(settings, bins, full);
                    channel.collect(hop, full);
                }
            }
            // The content that leaves now was heard the length of the frame
            // ago, so the stage holds every source by the same amount.
            let settled = self.position > frame as u64;
            for channel_index in 0..channels {
                let value = if settled {
                    self.channels[channel_index].pop_ready()
                } else {
                    0.0
                };
                samples[frame_index * channels + channel_index] = value;
            }
        }
        // The reduction the suppressor is holding, which is the mean of the
        // reductions the bands are holding.
        let mut total = 0.0f64;
        for channel in &self.channels {
            total += channel.depth_db;
        }
        self.depth_db = total / self.channels.len().max(1) as f64;
    }
}

/// The delay line that holds samples back so one stream can be lined up with
/// another that went through a slower stage.
#[derive(Clone, Debug)]
pub struct DelayLine {
    /// The lines, one per channel.
    lines: Vec<VecDeque<f64>>,
    /// How many samples the line holds.
    length: usize,
}

impl DelayLine {
    /// A line that holds the given number of samples.
    pub fn new(length: usize, channels: usize) -> Self {
        Self {
            lines: (0..channels.max(1)).map(|_| VecDeque::new()).collect(),
            length,
        }
    }

    /// The number of samples the line holds.
    pub fn length(&self) -> usize {
        self.length
    }

    /// Hold the samples back by the length of the line.
    ///
    /// The samples are interleaved and are written back in place. The line
    /// starts empty, so the first pieces come out as silence while the line
    /// fills.
    pub fn process(&mut self, samples: &mut [f64], channels: usize) {
        if channels == 0 || self.length == 0 {
            return;
        }
        let frames = samples.len() / channels;
        for frame_index in 0..frames {
            for channel_index in 0..channels {
                let value = samples[frame_index * channels + channel_index];
                let line = &mut self.lines[channel_index];
                line.push_back(value);
                let held = if line.len() > self.length {
                    line.pop_front().unwrap_or(0.0)
                } else {
                    0.0
                };
                samples[frame_index * channels + channel_index] = held;
            }
        }
    }
}

/// Sliding sum with a fresh, subtraction-free total every window. This
/// bounds floating-point drift even across long captures followed by silence.
struct EnergyWindow {
    length: usize,
    sum: f64,
    fresh: f64,
    count: usize,
}

impl EnergyWindow {
    fn new(length: usize) -> Self {
        Self {
            length,
            sum: 0.0,
            fresh: 0.0,
            count: 0,
        }
    }

    fn push(&mut self, history: &VecDeque<f64>, energy: f64) {
        if history.len() >= self.length {
            self.sum -= history[history.len() - self.length];
        }
        self.sum += energy;
        self.fresh += energy;
        self.count += 1;
        if self.count == self.length {
            self.sum = self.fresh;
            self.fresh = 0.0;
            self.count = 0;
        }
    }

    fn loudness(&self, available: usize) -> f64 {
        loudness_of(self.sum / available.min(self.length).max(1) as f64)
    }
}

/// Both windows end at the last received frame, including a partial final
/// block. The channels share one history of weighted energy per frame.
struct LoudnessMeter {
    /// The weighting filters, one pair per channel.
    filters: Vec<(Biquad, Biquad)>,
    /// The weight every channel carries in the measurement.
    weights: Vec<f64>,
    history: VecDeque<f64>,
    momentary: EnergyWindow,
    short_term: EnergyWindow,
}

impl LoudnessMeter {
    /// A meter for a programme of the given rate and channel count, measured on
    /// the given rendered speaker positions when the layout is not one the
    /// published channel orders cover.
    fn new(
        rate: u32,
        channels: usize,
        positions: &[crate::audio_restoration::LoudnessChannelPosition],
    ) -> R<Self> {
        let (shelf, rumble) = weighting_filters(rate as f64);
        let weights = if positions.is_empty() {
            crate::audio_restoration::measurement_weights(channels)
        } else {
            crate::audio_restoration::measurement_weights_for(channels, Some(positions))?
        };
        if weights.len() != channels {
            return Err(format!(
                "ITU-R BS.1770-6 Annex 3 needs speaker positions for a {channels}-channel live voice source"
            ));
        }
        let length = (rate as usize)
            .checked_mul(3)
            .ok_or("Loudness window overflow")?;
        let mut history = VecDeque::new();
        history
            .try_reserve_exact(length)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            filters: (0..channels.max(1)).map(|_| (shelf, rumble)).collect(),
            weights,
            history,
            momentary: EnergyWindow::new((0.4 * f64::from(rate)).round().max(1.0) as usize),
            short_term: EnergyWindow::new(length),
        })
    }

    /// Measure the samples of the programme.
    fn measure(&mut self, samples: &[f64], channels: usize) {
        for frame in samples.chunks_exact(channels) {
            let mut energy = 0.0;
            for (channel_index, &value) in frame.iter().enumerate() {
                let (shelf, rumble) = &mut self.filters[channel_index];
                let weighted = rumble.process(shelf.process(value));
                energy += weighted * weighted * self.weights[channel_index];
            }
            self.momentary.push(&self.history, energy);
            self.short_term.push(&self.history, energy);
            if self.history.len() == self.short_term.length {
                self.history.pop_front();
            }
            self.history.push_back(energy);
        }
    }

    fn momentary(&self) -> f64 {
        self.momentary.loudness(self.history.len())
    }

    fn short_term(&self) -> f64 {
        self.short_term.loudness(self.history.len())
    }
}

/// The state of the loudness stage for one programme.
struct LoudnessStage {
    /// The channels of the programme.
    channels: usize,
    /// The measurement of the programme as it arrives.
    input_meter: LoudnessMeter,
    /// The scratch the channels of one frame are measured in.
    plane: Vec<f64>,
    /// The gain the ride is holding, in decibels.
    ride_db: f64,
    /// How quickly the ride follows its target.
    ride_coefficient: f64,
    /// The gain the limiter is holding.
    limiter_gain: f64,
    /// How quickly the limiter closes on a peak.
    attack_coefficient: f64,
    /// How quickly the limiter lets go again.
    release_coefficient: f64,
    /// The ceiling the peaks are held under, a little under the ceiling
    /// itself so a peak that sits between two samples stays under it.
    guard: f64,
    /// The delay lines of the limiter, one per channel.
    lines: Vec<LimiterLine>,
    /// The true-peak detectors, one per channel.
    detectors: Vec<TruePeakChannel>,
    /// The loudest true peak the limiter saw.
    true_peak: f64,
}

impl LoudnessStage {
    /// A stage for a programme of the given rate and channel count.
    fn new(rate: u32, channels: usize, settings: &LoudnessSettings, delay: usize) -> R<Self> {
        let lookahead = delay - OVERSAMPLE_HALF;
        let ride_ms = settings.ride_ms;
        let release_ms = settings.release_ms;
        let ceiling = 10f64.powf(settings.ceiling_dbtp / 20.0);
        Ok(Self {
            channels,
            input_meter: LoudnessMeter::new(rate, channels, &settings.channel_positions)?,
            plane: vec![0.0; channels.max(1)],
            ride_db: 0.0,
            ride_coefficient: 1.0 - (-1.0 / (ride_ms / 1000.0 * rate as f64)).exp(),
            limiter_gain: 1.0,
            attack_coefficient: 1.0 - (-1.0 / (settings.attack_ms / 1000.0 * rate as f64)).exp(),
            release_coefficient: 1.0 - (-1.0 / (release_ms / 1000.0 * rate as f64)).exp(),
            guard: ceiling * LIMITER_GUARD,
            lines: (0..channels)
                .map(|_| LimiterLine::new(delay))
                .collect::<R<_>>()?,
            detectors: (0..channels)
                .map(|_| TruePeakChannel::new(lookahead))
                .collect::<R<_>>()?,
            true_peak: 0.0,
        })
    }

    /// The delay the limiter adds, in samples.
    fn latency(&self) -> usize {
        self.lines.first().map(|line| line.length()).unwrap_or(0)
    }
}

/// The delay line of the limiter for one channel.
///
/// The line holds the samples back so the limiter can look at what is coming
/// before it lets it out.
struct LimiterLine {
    /// The samples waiting to be let out, oldest first.
    queue: VecDeque<f64>,
    /// How many samples the line holds.
    length: usize,
}

impl LimiterLine {
    /// A line that holds the given number of samples.
    fn new(length: usize) -> R<Self> {
        let mut queue = VecDeque::new();
        queue
            .try_reserve_exact(length + 1)
            .map_err(|e| e.to_string())?;
        Ok(Self { queue, length })
    }

    /// How many samples the line holds.
    fn length(&self) -> usize {
        self.length
    }

    /// Put a sample into the line and take the sample that is ready out.
    fn push(&mut self, value: f64) -> f64 {
        self.queue.push_back(value);
        if self.queue.len() > self.length {
            self.queue.pop_front().unwrap_or(0.0)
        } else {
            0.0
        }
    }
}

/// The true-peak detector of the limiter for one channel.
///
/// The kernel is the eight-times oversampled interpolation filter of the
/// loudness measurement, so the limiter holds the ceiling of the same peak
/// the measurement reports. A position is closed once the samples on both
/// sides of it have arrived, and that half of the kernel is what the
/// limiter's look-ahead carries.
struct TruePeakDetector {
    /// The eight interpolation phases of the kernel.
    phases: [[f64; OVERSAMPLE_WIDTH]; OVERSAMPLE_PHASES],
    /// The samples the kernel works on, oldest first.
    history: [f64; OVERSAMPLE_WIDTH],
    filled: usize,
}

impl TruePeakDetector {
    /// A detector with the kernel of the loudness measurement.
    fn new() -> Self {
        Self {
            phases: interpolation_phases(),
            history: [0.0; OVERSAMPLE_WIDTH],
            filled: OVERSAMPLE_HALF,
        }
    }

    /// Add a sample and report the peak of the position that is now closed.
    ///
    /// The window of the kernel reaches half of the kernel to either side of
    /// the position, so the peak of a position is reported once the sample
    /// half a kernel after it has arrived.
    fn push(&mut self, value: f64) -> Option<f64> {
        self.history.rotate_left(1);
        self.history[OVERSAMPLE_WIDTH - 1] = value;
        if self.filled < OVERSAMPLE_WIDTH {
            self.filled += 1;
            if self.filled < OVERSAMPLE_WIDTH {
                return None;
            }
        }
        let mut peak = self.history[OVERSAMPLE_HALF].abs();
        for phase in self.phases.iter() {
            let mut sum = 0.0f64;
            for (index, &tap) in phase.iter().enumerate() {
                sum += tap * self.history[index];
            }
            peak = peak.max(sum.abs());
        }
        Some(peak)
    }
}

/// The true-peak detector and the moving window of one channel.
struct TruePeakChannel {
    /// The detector that finds the peak of every position.
    detector: TruePeakDetector,
    /// The largest peak that is on its way.
    peaks: PeakWindow,
}

impl TruePeakChannel {
    /// A detector for one channel.
    fn new(lookahead: usize) -> R<Self> {
        Ok(Self {
            detector: TruePeakDetector::new(),
            peaks: PeakWindow::new(lookahead + 1)?,
        })
    }
}

/// The voice chain over one capture.
///
/// The chain holds the state of every source it has been given and the state
/// of the programme it is riding. The sources are the microphones: the noise
/// comes out of them and their sibilance is controlled. The programme is
/// what the desk hears: the loudness is ridden to its target and held under
/// the ceiling.
pub struct VoiceChain {
    /// The settings the chain runs at.
    settings: VoiceChainSettings,
    /// The rate the chain runs at.
    rate: u32,
    /// The channels the chain runs at.
    channels: usize,
    /// The suppressor of every source.
    sources: Vec<NoiseSuppressor>,
    /// The sibilance control of every channel of every source.
    sibilance: Vec<Vec<Option<SibilanceControl>>>,
    /// The settings the sibilance controls were built at.
    de_esser_settings: Option<DeEsserSettings>,
    /// The lines that keep the sources that are not processed in step.
    alignment: Vec<DelayLine>,
    /// The loudness stage of the programme.
    programme: Option<LoudnessStage>,
    /// Output metering also runs when the ride and limiter are bypassed.
    output_meter: LoudnessMeter,
    output_detectors: Vec<TruePeakDetector>,
    output_true_peak: f64,
    /// What the chain measured.
    report: VoiceChainReport,
}

impl VoiceChain {
    /// A chain for a capture of the given rate and channel count.
    pub fn new(rate: u32, channels: usize, settings: &VoiceChainSettings) -> R<Self> {
        if rate == 0 {
            return Err("live_voice_chain: the chain needs a rate above zero".to_string());
        }
        if channels == 0 {
            return Err("live_voice_chain: the chain needs at least one channel".to_string());
        }
        let mut chain = Self {
            settings: settings.clone(),
            rate,
            channels,
            sources: Vec::new(),
            sibilance: Vec::new(),
            de_esser_settings: None,
            alignment: Vec::new(),
            programme: None,
            output_meter: LoudnessMeter::new(rate, channels, &settings.loudness.channel_positions)?,
            output_detectors: (0..channels).map(|_| TruePeakDetector::new()).collect(),
            output_true_peak: 0.0,
            report: VoiceChainReport::default(),
        };
        chain.apply(settings)?;
        Ok(chain)
    }

    /// The settings the chain runs at.
    pub fn settings(&self) -> &VoiceChainSettings {
        &self.settings
    }

    /// Run the chain at other settings.
    pub fn apply(&mut self, settings: &VoiceChainSettings) -> R<()> {
        let delay = settings.latency_frames(self.rate, self.channels)?;
        if settings.loudness.enabled {
            if self.programme.is_none() || self.settings.loudness != settings.loudness {
                let front = if settings.noise.enabled {
                    settings.noise.quality.frame()
                } else {
                    0
                };
                self.programme = Some(LoudnessStage::new(
                    self.rate,
                    self.channels,
                    &settings.loudness,
                    delay - front,
                )?);
            }
        } else {
            self.programme = None;
        }
        let reset = self.settings.noise.enabled != settings.noise.enabled;
        self.settings = settings.clone();
        // The sources keep their state when the settings change, so the floor
        // a source has learned survives a change of strength.
        let quality = settings.noise.quality;
        while self.sources.is_empty() {
            self.sources
                .push(NoiseSuppressor::new(self.channels, quality));
            self.sibilance
                .push((0..self.channels).map(|_| None).collect());
            self.alignment.push(DelayLine::new(0, self.channels));
        }
        for source in &mut self.sources {
            if reset || source.frame != quality.frame() {
                *source = NoiseSuppressor::new(self.channels, quality);
            }
        }
        // The suppressor holds the length of its frame whether it takes the
        // noise out or not, so the sources stay in step with each other.
        let latency = self.source_latency();
        for line in &mut self.alignment {
            if line.length() != latency {
                *line = DelayLine::new(latency, self.channels);
            }
        }
        // The sibilance control is built from the settings it works at, so
        // it is built again when those settings change and kept when they do
        // not, so the control does not start over.
        if settings.de_esser.enabled {
            if self.de_esser_settings.as_ref() != Some(&settings.de_esser) {
                for source in &mut self.sibilance {
                    for control in source.iter_mut() {
                        *control = SibilanceControl::new(&settings.de_esser, self.rate as f64);
                    }
                }
                self.de_esser_settings = Some(settings.de_esser.clone());
            }
        } else {
            for source in &mut self.sibilance {
                for control in source.iter_mut() {
                    *control = None;
                }
            }
            self.de_esser_settings = None;
        }
        Ok(())
    }

    /// The delay the chain adds to a source, in samples.
    ///
    /// The suppressor holds the length of its frame, so a source that goes
    /// through it is that much behind the sources that do not.
    pub fn source_latency(&self) -> usize {
        if !self.settings.noise.enabled {
            return 0;
        }
        self.sources
            .first()
            .map(|source| source.latency())
            .unwrap_or(0)
    }

    /// The delay the chain adds to the programme, in samples.
    pub fn programme_latency(&self) -> usize {
        self.programme
            .as_ref()
            .map(|stage| stage.latency())
            .unwrap_or(0)
    }

    /// The delay the chain adds in all, in samples.
    pub fn latency(&self) -> usize {
        self.source_latency() + self.programme_latency()
    }

    /// What the chain measured while it ran.
    pub fn report(&self) -> &VoiceChainReport {
        &self.report
    }

    fn check_samples(&self, samples: &[f64]) -> R<()> {
        if samples.len() % self.channels != 0 || samples.iter().any(|x| !x.is_finite()) {
            return Err("The voice chain requires complete frames of finite PCM".into());
        }
        Ok(())
    }

    /// Take the noise out of a microphone source and control its sibilance.
    ///
    /// The samples are interleaved and are written back in place. The stage
    /// holds the length of its frame, so a source that is processed is that
    /// much behind the sources that are not.
    pub fn process_source(&mut self, source: usize, samples: &mut [f64]) -> R<()> {
        self.check_samples(samples)?;
        if samples.is_empty() {
            return Ok(());
        }
        if source >= self.sources.len() {
            while self.sources.len() <= source {
                let quality = self.settings.noise.quality;
                self.sources
                    .push(NoiseSuppressor::new(self.channels, quality));
                self.sibilance
                    .push((0..self.channels).map(|_| None).collect());
                if self.alignment.len() < self.sources.len() {
                    self.alignment
                        .push(DelayLine::new(self.source_latency(), self.channels));
                }
            }
            if self.settings.de_esser.enabled {
                for source_controls in &mut self.sibilance {
                    for control in source_controls.iter_mut() {
                        if control.is_none() {
                            *control =
                                SibilanceControl::new(&self.settings.de_esser, self.rate as f64);
                        }
                    }
                }
            }
        }
        let settings = self.settings.noise.clone();
        if settings.enabled {
            let suppressor = &mut self.sources[source];
            suppressor.process(samples, self.channels, &settings);
        }
        let channels = self.channels;
        let frames = samples.len() / channels;
        // The control works on one channel at a time and every channel holds
        // its own state, so one channel does not read the envelope the other
        // one left behind.
        let mut plane = if self.settings.de_esser.enabled {
            vec![0.0f64; frames]
        } else {
            Vec::new()
        };
        for channel_index in 0..channels {
            let Some(control) = self.sibilance[source][channel_index].as_mut() else {
                continue;
            };
            for frame_index in 0..frames {
                plane[frame_index] = samples[frame_index * channels + channel_index];
            }
            let outcome = control.process(&mut plane);
            self.report.sibilance_db = self.report.sibilance_db.max(outcome.reduction_db);
            for frame_index in 0..frames {
                samples[frame_index * channels + channel_index] = plane[frame_index];
            }
        }
        if settings.enabled {
            self.report.noise_floor_db = self.sources[source].floor_db();
            self.report.noise_reduction_db = self.sources[source].depth_db();
        }
        Ok(())
    }

    /// Hold a source that is not processed in step with the ones that are.
    ///
    /// The samples are interleaved and are written back in place.
    pub fn process_bypass(&mut self, source: usize, samples: &mut [f64]) -> R<()> {
        self.check_samples(samples)?;
        let latency = self.source_latency();
        if latency == 0 || samples.is_empty() {
            return Ok(());
        }
        while self.alignment.len() <= source {
            self.alignment.push(DelayLine::new(latency, self.channels));
        }
        let line = &mut self.alignment[source];
        if line.length() != latency {
            *line = DelayLine::new(latency, self.channels);
        }
        line.process(samples, self.channels);
        Ok(())
    }

    /// Ride the loudness of the programme to its target and hold it under the
    /// ceiling.
    ///
    /// The samples are interleaved and are written back in place. The stage
    /// holds the samples for the length of its look-ahead, so the programme
    /// is that much behind the sources it is made of.
    pub fn process_programme(&mut self, samples: &mut [f64]) -> R<()> {
        self.check_samples(samples)?;
        if samples.is_empty() {
            return Ok(());
        }
        self.apply_programme(samples)?;
        self.output_meter.measure(samples, self.channels);
        for frame in samples.chunks_exact(self.channels) {
            for (detector, &sample) in self.output_detectors.iter_mut().zip(frame) {
                let peak = detector.push(sample).unwrap_or_default().max(sample.abs());
                self.output_true_peak = self.output_true_peak.max(peak);
            }
        }
        self.report.momentary_lufs = self.output_meter.momentary();
        self.report.short_term_lufs = self.output_meter.short_term();
        self.report.true_peak_dbtp = 20.0 * self.output_true_peak.max(1e-12).log10();
        Ok(())
    }

    // Files are metered after removing the delay and quantizing the PCM.
    fn apply_programme(&mut self, samples: &mut [f64]) -> R<()> {
        let Some(stage) = self.programme.as_mut() else {
            return Ok(());
        };
        let settings = self.settings.loudness.clone();
        let channels = stage.channels;
        let frames = samples.len() / channels;
        let target = settings.target_lufs;
        let max_boost = settings.max_boost_db;
        let max_cut = settings.max_cut_db;
        for frame_index in 0..frames {
            // The programme is measured as it arrives, so the ride is worked
            // out from the loudness of the programme and not from the
            // loudness of the programme with the ride already on it. A ride
            // that measured its own work would need twice the gain to reach
            // the target and would settle at half of it.
            for channel_index in 0..channels {
                stage.plane[channel_index] = samples[frame_index * channels + channel_index];
            }
            stage.input_meter.measure(&stage.plane, channels);

            // The ride follows the target as long as the programme is above
            // the gate, and holds its gain through the quiet parts.
            let measured = stage.input_meter.short_term();
            if measured > crate::audio_restoration::ABSOLUTE_GATE {
                let wanted = (target - measured).clamp(-max_cut, max_boost);
                stage.ride_db += stage.ride_coefficient * (wanted - stage.ride_db);
            }
            let ride = 10f64.powf(stage.ride_db / 20.0);
            for channel_index in 0..channels {
                samples[frame_index * channels + channel_index] *= ride;
            }

            // The limiter looks at what is on its way and holds the ceiling.
            // The peak of a position is only known once the samples on both
            // sides of it have arrived, and the look-ahead carries that half
            // of the kernel, so the peak of the sample that is let out now
            // was already found when the gain for it was worked out.
            for channel_index in 0..channels {
                let value = samples[frame_index * channels + channel_index];
                if let Some(peak) = stage.detectors[channel_index].detector.push(value) {
                    stage.detectors[channel_index].peaks.push(peak);
                }
                let held = stage.lines[channel_index].push(value);
                samples[frame_index * channels + channel_index] = held;
            }
            let mut peak = 0.0f64;
            for channel in &stage.detectors {
                peak = peak.max(channel.peaks.maximum());
            }
            stage.true_peak = stage.true_peak.max(peak);
            let required = if peak > stage.guard {
                (stage.guard / peak).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let coefficient = if required < stage.limiter_gain {
                stage.attack_coefficient
            } else {
                stage.release_coefficient
            };
            stage.limiter_gain += coefficient * (required - stage.limiter_gain);
            // The smoothed attack can still be above the safe gain when a
            // short lookahead expires. Enforce the linked bound at release.
            let departing = stage
                .detectors
                .iter()
                .filter_map(|channel| channel.peaks.values.front().copied())
                .fold(0.0, f64::max);
            if departing > stage.guard {
                stage.limiter_gain = stage.limiter_gain.min(stage.guard / departing);
            }
            let gain = stage.limiter_gain;
            for channel_index in 0..channels {
                samples[frame_index * channels + channel_index] *= gain;
            }
        }
        self.report.ride_db = stage.ride_db;
        self.report.limiter_db = 20.0 * stage.limiter_gain.max(1e-9).log10();
        self.report.limiter_peak_dbtp = 20.0 * stage.true_peak.max(1e-12).log10();
        self.check_samples(samples)
    }

    /// Run the whole chain over a recording and keep it in step with the
    /// picture.
    ///
    /// The chain holds the programme back by the length of its stages, so the
    /// front of the recording is taken off and the end is filled to the same
    /// length. The samples are interleaved and are written back in place.
    pub fn process_recording(&mut self, samples: &mut [f64]) -> R<()> {
        self.check_samples(samples)?;
        self.recording(samples, false)
    }

    /// Meter exactly the PCM supplied to the media encoder.
    pub fn process_recording_pcm(&mut self, samples: &mut [f64]) -> R<()> {
        self.check_samples(samples)?;
        self.recording(samples, true)
    }

    fn recording(&mut self, samples: &mut [f64], pcm: bool) -> R<()> {
        if samples.is_empty() {
            return Err("The voice recording contains no samples".into());
        }
        // A file is a new programme. Delay queues, filters and meter
        // histories from an earlier file must not bleed into its opening.
        if !self.output_meter.history.is_empty() {
            *self = Self::new(self.rate, self.channels, &self.settings)?;
        }
        let channels = self.channels;
        let delay = self
            .latency()
            .checked_mul(channels)
            .ok_or("Voice delay overflow")?;
        // Process the body in place. Only the delayed tail needs extra storage.
        let mut tail = Vec::new();
        tail.try_reserve_exact(delay).map_err(|e| e.to_string())?;
        tail.resize(delay, 0.0);
        self.process_source(0, samples)?;
        self.apply_programme(samples)?;
        if delay != 0 {
            let floor = self.report.noise_floor_db;
            let reduction = self.report.noise_reduction_db;
            self.process_source(0, &mut tail)?;
            // Padding for the limiter must not replace a measured room
            // floor with silence. Short clips need their first padded FFT.
            if samples.len() / channels >= self.source_latency() {
                self.report.noise_floor_db = floor;
                self.report.noise_reduction_db = reduction;
            }
            self.apply_programme(&mut tail)?;
            let n = samples.len();
            let retained = n.saturating_sub(delay);
            if retained != 0 {
                samples.copy_within(delay.., 0);
            }
            samples[retained..].copy_from_slice(&tail[delay.saturating_sub(n)..]);
        }
        if pcm {
            for sample in samples.iter_mut() {
                *sample = f64::from(*sample as f32);
            }
        }
        self.check_samples(samples)?;
        // Close the interpolation window at both file boundaries, including
        // recordings shorter than one analysis frame and bypassed programmes.
        let mut peak = self.recording_peak(samples);
        if let Some(stage) = &self.programme {
            let ceiling = 10f64.powf(self.settings.loudness.ceiling_dbtp / 20.0);
            if peak > ceiling {
                let correction = stage.guard / peak;
                for value in samples.iter_mut() {
                    *value *= correction;
                    if pcm {
                        *value = f64::from(*value as f32);
                    }
                }
                self.report.limiter_db += 20.0 * correction.log10();
                peak = self.recording_peak(samples);
            }
        }
        self.output_meter.measure(samples, channels);
        self.report.momentary_lufs = self.output_meter.momentary();
        self.report.short_term_lufs = self.output_meter.short_term();
        self.report.true_peak_dbtp = 20.0 * peak.max(1e-12).log10();
        Ok(())
    }

    fn recording_peak(&self, samples: &[f64]) -> f64 {
        let mut peak = 0.0f64;
        for index in 0..self.channels {
            let mut detector = TruePeakDetector::new();
            for value in samples[index..]
                .iter()
                .step_by(self.channels)
                .copied()
                .chain(std::iter::repeat_n(0.0, OVERSAMPLE_HALF))
            {
                if let Some(measured) = detector.push(value) {
                    peak = peak.max(measured);
                }
            }
        }
        peak
    }
}

#[cfg(test)]
mod live_voice_chain_tests {
    use super::*;

    /// The rate the tests run at.
    const RATE: u32 = 48_000;

    /// A sine wave of the given frequency and level.
    fn sine(frequency: f64, seconds: f64, amplitude: f64) -> Vec<f64> {
        let count = (RATE as f64 * seconds) as usize;
        (0..count)
            .map(|index| amplitude * (2.0 * PI * frequency * index as f64 / RATE as f64).sin())
            .collect()
    }

    /// Noise of the given level, from a fixed sequence so a test is repeatable.
    fn noise(seconds: f64, amplitude: f64) -> Vec<f64> {
        let count = (RATE as f64 * seconds) as usize;
        let mut state = 0x2545_f491_4f6c_dd1du64;
        (0..count)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state as f64 / u64::MAX as f64 * 2.0 - 1.0) * amplitude
            })
            .collect()
    }

    /// The level of a signal, in decibels below full scale.
    fn level_db(samples: &[f64]) -> f64 {
        let sum: f64 = samples.iter().map(|sample| sample * sample).sum();
        10.0 * (sum / samples.len().max(1) as f64).max(1e-20).log10()
    }

    #[test]
    fn the_presets_carry_the_levels_they_are_named_for() {
        assert_eq!(VoicePreset::Podcast.settings().loudness.target_lufs, -16.0);
        assert_eq!(
            VoicePreset::Streaming.settings().loudness.target_lufs,
            -14.0
        );
        assert_eq!(
            VoicePreset::Broadcast.settings().loudness.target_lufs,
            -23.0
        );
        assert!(!VoicePreset::Off.settings().active());
        assert!(VoicePreset::Podcast.settings().active());
    }

    /// Eleven speakers spread round the listener, a layout no published channel
    /// order covers.
    fn eleven_speaker_positions() -> Vec<crate::audio_restoration::LoudnessChannelPosition> {
        (0..11)
            .map(|index| crate::audio_restoration::LoudnessChannelPosition {
                azimuth_degrees: -180.0 + 36.0 * index as f64,
                elevation_degrees: 0.0,
                low_frequency_effect: false,
            })
            .collect()
    }

    /// A voice chain that reports the level it was given, so a test can read
    /// what the declared layout measured.
    fn measured_live_settings(
        positions: Vec<crate::audio_restoration::LoudnessChannelPosition>,
    ) -> VoiceChainSettings {
        let mut settings = VoiceChainSettings::from_preset(VoicePreset::Broadcast);
        settings.loudness.enabled = true;
        // The ride is held flat so the reading is the layout's, not the ride's.
        settings.loudness.max_boost_db = 0.0;
        settings.loudness.max_cut_db = 0.0;
        settings.loudness.channel_positions = positions;
        settings
    }

    fn live_voice_loudness(
        positions: Vec<crate::audio_restoration::LoudnessChannelPosition>,
    ) -> f64 {
        let settings = measured_live_settings(positions);
        let mut chain = VoiceChain::new(RATE, 11, &settings).expect("chain");
        let mut samples = vec![0.0f64; RATE as usize * 11];
        for (index, value) in samples.iter_mut().enumerate() {
            *value = 0.3 * (2.0 * PI * 440.0 * (index / 11) as f64 / RATE as f64).sin();
        }
        chain.process_programme(&mut samples).expect("programme");
        chain.report().momentary_lufs
    }

    #[test]
    fn a_live_voice_source_beyond_eight_channels_is_measured_on_its_positions() {
        let spread = eleven_speaker_positions();
        let loudness = live_voice_loudness(spread.clone());
        assert!(
            loudness.is_finite(),
            "an advanced live layout must be measured, not refused"
        );

        // Ten of the eleven speakers handed to the low-frequency effects
        // channel drop out of the measurement, which no channel count alone
        // could have said.
        let mostly_lfe: Vec<crate::audio_restoration::LoudnessChannelPosition> = (0..11)
            .map(|index| crate::audio_restoration::LoudnessChannelPosition {
                azimuth_degrees: -180.0 + 36.0 * index as f64,
                elevation_degrees: 0.0,
                low_frequency_effect: index > 0,
            })
            .collect();
        // The weight each of those two layouts asks a channel to carry: a
        // middle-layer speaker counts for more than one, and a channel handed
        // to the low-frequency effects channel counts for nothing.
        let declared_power = |positions: &[crate::audio_restoration::LoudnessChannelPosition]| {
            positions
                .iter()
                .map(|position| {
                    if position.low_frequency_effect {
                        0.0
                    } else if position.elevation_degrees.abs() < 30.0
                        && (60.0..=120.0).contains(&position.azimuth_degrees.abs())
                    {
                        1.41
                    } else {
                        1.0
                    }
                })
                .sum::<f64>()
        };
        let apart = 10.0 * (declared_power(&spread) / declared_power(&mostly_lfe)).log10();
        let quiet = live_voice_loudness(mostly_lfe);
        assert!(
            (loudness - quiet - apart).abs() < 0.1,
            "the declared layout reads {loudness} against {quiet}, {apart} LU apart"
        );

        // The same source without declared positions has no published weights
        // to fall back on, so it must be refused rather than weighted equally.
        let undeclared = measured_live_settings(Vec::new());
        undeclared.validate().expect("no positions is valid");
        assert!(
            VoiceChain::new(RATE, 11, &undeclared).is_err(),
            "eleven channels without positions have no published weights"
        );
    }

    #[test]
    fn the_rendered_positions_travel_with_the_settings() {
        let positions = eleven_speaker_positions();
        let settings = measured_live_settings(positions.clone());

        let values = settings.to_values();
        assert_eq!(values.len(), FIELD_NAMES.len());
        assert!(values
            .get("voice_loudness_channel_positions")
            .and_then(Value::as_array)
            .is_some_and(|entries| entries.len() == 11));

        let read_back = VoiceChainSettings::from_values(&values).expect("the settings round-trip");
        assert_eq!(read_back.loudness.channel_positions, positions);
        assert_eq!(read_back, settings);

        // A value that is not a list of positions is refused rather than
        // quietly read as the published layout.
        for bad in [
            serde_json::json!({"azimuth_degrees": 0.0}),
            serde_json::json!([{"azimuth_degrees": 0.0}]),
            serde_json::json!([{"azimuth_degrees": 0.0, "elevation_degrees": 120.0}]),
            serde_json::json!([{"azimuth_degrees": 0.0, "elevation_degrees": 0.0, "low_frequency_effect": "yes"}]),
        ] {
            let mut values = settings.to_values();
            values.insert("voice_loudness_channel_positions".into(), bad.clone());
            assert!(
                VoiceChainSettings::from_values(&values).is_err(),
                "{bad} must be refused"
            );
        }
    }

    #[test]
    fn the_chain_is_off_until_it_is_asked_for() {
        let settings = VoiceChainSettings::default();
        let mut chain = VoiceChain::new(RATE, 2, &settings).expect("chain");
        let mut samples = sine(440.0, 0.05, 0.5);
        let before = samples.clone();
        chain.process_source(0, &mut samples).expect("source");
        chain.process_programme(&mut samples).expect("programme");
        assert_eq!(samples, before);
        assert_eq!(chain.latency(), 0);
    }

    #[test]
    fn the_suppressor_takes_the_room_noise_out_and_keeps_the_voice() {
        let settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        let mut chain = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = noise(0.5, 0.02);
        samples.extend(sine(220.0, 0.5, 0.3));
        let noise_level = level_db(&samples[..RATE as usize / 2]);
        let speech_level = level_db(&samples[RATE as usize / 2..]);
        chain.process_source(0, &mut samples).expect("source");
        let after_noise = level_db(&samples[..RATE as usize / 2]);
        let after_speech = level_db(&samples[RATE as usize / 2..]);
        assert!(
            after_noise < noise_level - 3.0,
            "the room noise must come down, was {noise_level:.1} now {after_noise:.1}"
        );
        assert!(
            after_speech > speech_level - 3.0,
            "the voice must stay, was {speech_level:.1} now {after_speech:.1}"
        );
    }

    #[test]
    fn the_suppressor_never_cancels_a_voice_that_never_stops() {
        let settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        let mut chain = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = sine(220.0, 1.0, 0.3);
        let before = level_db(&samples);
        chain.process_source(0, &mut samples).expect("source");
        let after = level_db(&samples);
        assert!(
            after > before - 3.0,
            "a voice that never stops must not be cancelled, was {before:.1} now {after:.1}"
        );
    }

    #[test]
    fn the_suppressor_carries_its_state_across_the_pieces_of_a_capture() {
        let settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        let mut whole = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut pieces = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = noise(0.3, 0.02);
        samples.extend(sine(220.0, 0.3, 0.3));
        let mut apart = samples.clone();
        whole.process_source(0, &mut samples).expect("whole");
        let chunk = 1024usize;
        for start in (0..apart.len()).step_by(chunk) {
            let end = (start + chunk).min(apart.len());
            pieces
                .process_source(0, &mut apart[start..end])
                .expect("piece");
        }
        let difference = apart
            .iter()
            .zip(samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, |worst, value| worst.max(value));
        assert!(
            difference < 1e-9,
            "the pieces must be the same as the whole, they differ by {difference:.3}"
        );
    }

    #[test]
    fn the_loudness_stage_rides_the_programme_to_its_target() {
        let mut settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        settings.loudness.enabled = true;
        settings.loudness.target_lufs = -16.0;
        settings.loudness.ride_ms = 200.0;
        let mut chain = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = sine(440.0, 6.0, 0.1);
        chain.process_programme(&mut samples).expect("programme");
        let report = chain.report();
        assert!(
            (report.short_term_lufs - -16.0).abs() < 2.0,
            "the programme must ride to its target, it sits at {:.1}",
            report.short_term_lufs
        );
    }

    #[test]
    fn the_limiter_holds_the_ceiling_of_a_loud_passage() {
        let mut settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        settings.loudness.enabled = true;
        settings.loudness.ceiling_dbtp = -1.0;
        let mut chain = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = sine(440.0, 2.0, 0.9);
        chain.process_programme(&mut samples).expect("programme");
        let peak = samples
            .iter()
            .map(|sample| sample.abs())
            .fold(0.0f64, |worst, sample| worst.max(sample));
        assert!(
            peak <= 10f64.powf(-1.0 / 20.0) + 0.02,
            "the ceiling must hold, the peak was {peak:.3}"
        );
    }

    #[test]
    fn the_limiter_is_linked_across_the_channels() {
        let mut settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        settings.loudness.enabled = true;
        let mut chain = VoiceChain::new(RATE, 2, &settings).expect("chain");
        let mut samples = vec![0.0f64; 4096];
        for (index, value) in samples.iter_mut().enumerate() {
            *value = if index % 2 == 0 { 0.95 } else { 0.1 };
        }
        chain.process_programme(&mut samples).expect("programme");
        let peak = samples
            .iter()
            .map(|sample| sample.abs())
            .fold(0.0f64, |worst, sample| worst.max(sample));
        assert!(
            peak <= 10f64.powf(-1.0 / 20.0) + 0.02,
            "one loud channel must hold the other down, the peak was {peak:.3}"
        );
    }

    #[test]
    fn the_recording_keeps_its_length_and_its_place() {
        let settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        let mut chain = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = noise(0.2, 0.02);
        samples.extend(sine(220.0, 0.2, 0.3));
        let length = samples.len();
        chain.process_recording(&mut samples).expect("recording");
        assert_eq!(samples.len(), length);
        // The tail of the recording holds the voice again, so the chain has
        // not thrown the programme away.
        assert!(samples[length - 100..]
            .iter()
            .any(|sample| sample.abs() > 0.05));
    }

    #[test]
    fn the_pieces_of_a_capture_join_up_without_a_step() {
        // A piece that does not end on a frame boundary must still come out
        // the same as the whole capture.
        let settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        let mut whole = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut pieces = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let mut samples = noise(0.3, 0.02);
        samples.extend(sine(220.0, 0.3, 0.3));
        let mut apart = samples.clone();
        whole.process_source(0, &mut samples).expect("whole");
        let chunk = 1000usize;
        for start in (0..apart.len()).step_by(chunk) {
            let end = (start + chunk).min(apart.len());
            pieces
                .process_source(0, &mut apart[start..end])
                .expect("piece");
        }
        let difference = apart
            .iter()
            .zip(samples.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f64, |worst, value| worst.max(value));
        assert!(
            difference < 1e-9,
            "the pieces must be the same as the whole, they differ by {difference:.3}"
        );
    }

    #[test]
    fn the_suppressor_holds_the_delay_it_says_it_holds() {
        let mut settings = VoiceChainSettings::from_preset(VoicePreset::Podcast);
        settings.de_esser.enabled = false;
        let mut chain = VoiceChain::new(RATE, 1, &settings).expect("chain");
        let latency = chain.source_latency();
        assert_eq!(latency, VoiceQuality::Balanced.frame());
        let mut samples = vec![0.0f64; latency * 4];
        samples[0] = 1.0;
        chain.process_source(0, &mut samples).expect("source");
        let loudest = samples
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal))
            .map(|(index, value)| (index, *value))
            .expect("a sample");
        assert!(
            loudest.0 == latency,
            "the sound must come out the length of the frame later, it came out at {} and the frame is {latency}",
            loudest.0
        );
        assert!(loudest.1 > 0.1, "the sound must still be there");
    }

    #[test]
    fn recording_meter_follows_the_mix_and_resets_between_files() {
        let mut settings = VoicePreset::Off.settings();
        settings.de_esser.enabled = true;
        let hiss = sine(9_000.0, 0.08, 0.4);
        for mix in [0.0, 0.5, 1.0] {
            settings.de_esser.mix = mix;
            let mut chain = VoiceChain::new(RATE, 1, &settings).unwrap();
            let mut samples = hiss.clone();
            chain.process_recording(&mut samples).unwrap();
            let reduction = chain.report().sibilance_db;
            if mix == 0.0 {
                assert_eq!(reduction, 0.0);
                assert_eq!(samples, hiss);
            } else if mix == 0.5 {
                assert!(reduction > 3.0 && reduction < 6.0, "{reduction}");
            } else {
                assert!(reduction > 9.0, "{reduction}");
            }
            let mut silence = vec![0.0; 75];
            chain.process_recording(&mut silence).unwrap();
            assert!(silence.iter().all(|&v| v == 0.0));
            assert_eq!(chain.report().sibilance_db, 0.0);
            assert!(chain.report().short_term_lufs < -150.0);
        }
    }

    #[test]
    fn live_and_file_meters_include_the_last_partial_block_in_bypass() {
        let mut samples = vec![0.0; RATE as usize * 3];
        samples.extend(sine(997.0, 0.05, 0.25));
        let (mut shelf, mut rumble) = weighting_filters(f64::from(RATE));
        let energy: f64 = samples
            .iter()
            .map(|&s| rumble.process(shelf.process(s)).powi(2))
            .sum();
        let expected_momentary = loudness_of(energy / (0.4 * f64::from(RATE)));
        let expected_short = loudness_of(energy / (3.0 * f64::from(RATE)));
        // Direct convolution at the non-silent end. An abrupt cut can
        // produce an inter-sample peak above the original sine amplitude.
        let phases = interpolation_phases();
        let peak_at_end = |end: usize| {
            let mut peak = 0.0_f64;
            for i in RATE as usize * 3 - OVERSAMPLE_HALF..end {
                for phase in &phases {
                    let value: f64 = phase
                        .iter()
                        .enumerate()
                        .map(|(tap, gain)| {
                            gain * samples
                                .get(i + tap - OVERSAMPLE_HALF)
                                .copied()
                                .unwrap_or(0.0)
                        })
                        .sum();
                    peak = peak.max(value.abs());
                }
            }
            20.0 * peak.log10()
        };
        let live_peak = peak_at_end(samples.len() - OVERSAMPLE_HALF);
        let file_peak = peak_at_end(samples.len());
        let mut live = VoiceChain::new(RATE, 1, &VoicePreset::Off.settings()).unwrap();
        let mut file = VoiceChain::new(RATE, 1, &VoicePreset::Off.settings()).unwrap();
        let original = samples.clone();
        for block in samples.chunks_mut(317) {
            live.process_programme(block).unwrap();
        }
        file.process_recording(&mut samples).unwrap();
        assert_eq!(samples, original);
        for reading in [live.report(), file.report()] {
            assert!((reading.momentary_lufs - expected_momentary).abs() < 1e-9);
            assert!((reading.short_term_lufs - expected_short).abs() < 1e-9);
        }
        assert!((live.report().true_peak_dbtp - live_peak).abs() < 1e-9);
        assert!((file.report().true_peak_dbtp - file_peak).abs() < 1e-9);
    }

    #[test]
    fn repeated_peaks_expire_individually() {
        let mut window = PeakWindow::new(3).unwrap();
        for v in [1.0, 1.0, 0.3, 0.2] {
            window.push(v);
        }
        assert_eq!(window.maximum(), 1.0);
        window.push(0.1);
        assert_eq!(window.maximum(), 0.3);
    }

    #[test]
    fn voice_boundaries_are_sample_accurate_at_every_quality() {
        for preset in VoicePreset::all() {
            let mut settings = preset.settings();
            settings.loudness.enabled = false;
            settings.de_esser.enabled = false;
            settings.noise.strength = 0.0;
            let mut chain = VoiceChain::new(RATE, 2, &settings).unwrap();
            let mut samples = vec![0.0; 2 * 1357];
            samples[0] = 0.5;
            samples[2713] = -0.75;
            let before = samples.clone();
            chain.process_recording(&mut samples).unwrap();
            assert!(samples
                .iter()
                .zip(before)
                .all(|(a, b)| (a - b).abs() < 1e-10));
            assert!((chain.report().true_peak_dbtp - 20.0 * 0.75f64.log10()).abs() < 1e-8);
        }
    }

    #[test]
    fn voice_limiter_catches_first_and_last_impulses_at_minimum_delay() {
        let mut settings = VoicePreset::Off.settings();
        settings.loudness.enabled = true;
        settings.loudness.ceiling_dbtp = -12.0;
        settings.loudness.lookahead_ms = 0.0;
        settings.loudness.attack_ms = 30.0;
        let mut chain = VoiceChain::new(RATE, 2, &settings).unwrap();
        let mut samples = vec![1.0, 0.25, 0.0, 0.0, -1.0, -0.25];
        samples.resize(samples.len() + chain.latency() * 2, 0.0);
        chain.process_programme(&mut samples).unwrap();
        for index in [chain.latency() * 2, samples.len() - 2] {
            let peak = samples[index].abs();
            assert!(peak > 0.15 && peak <= 10f64.powf(-12.0 / 20.0), "{peak}");
            assert_eq!(samples[index + 1], samples[index] * 0.25);
        }
    }

    #[test]
    fn voice_settings_and_invalid_pcm_are_scoped_to_the_request() {
        let mut settings = VoicePreset::Broadcast.settings();
        settings.loudness.ride_ms = 685.0;
        settings.loudness.max_boost_db = 27.0;
        settings.loudness.lookahead_ms = 310.0;
        settings.loudness.release_ms = 6100.0;
        settings.de_esser.mix = 0.72;
        settings.noise.speech_presence = false;
        assert_eq!(
            VoiceChainSettings::from_values(&settings.to_values()).unwrap(),
            settings
        );
        let mut chain = VoiceChain::new(RATE, 2, &settings).unwrap();
        assert!(chain.process_source(0, &mut [0.1]).is_err());
        assert!(chain.process_programme(&mut [f64::NAN, 0.0]).is_err());
        let mut bad = settings.clone();
        bad.de_esser.split_hz = 24000.0;
        assert!(chain.apply(&bad).is_err());
        bad = settings.clone();
        bad.loudness.lookahead_ms = f64::MAX;
        assert!(chain.apply(&bad).is_err());
        assert_eq!(chain.settings(), &settings);
        chain.process_source(0, &mut [0.1, 0.1]).unwrap();
    }

    #[test]
    fn the_delay_line_holds_a_stream_back() {
        let mut line = DelayLine::new(4, 1);
        let mut samples = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        line.process(&mut samples, 1);
        assert_eq!(samples, vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0]);
    }
}
