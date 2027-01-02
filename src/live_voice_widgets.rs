//! The live voice chain widget: the declaration the widget draws from, the
//! state the widget holds and the binding that carries the voice settings
//! into the engine.
//!
//! The surface holds the preset the user chose and the manual values that
//! came with it. Choosing a preset brings the values that preset holds, and
//! the manual values then travel with the state and override the preset when
//! the chain runs. The reading the chain produced travels back to the widget.

use std::sync::OnceLock;

use serde_json::{json, Map, Value};

use crate::design_widgets::{self, Declaration};
use disc_library::live_voice_chain::{
    VoiceChain, VoiceChainReport, VoiceChainSettings, VoicePreset,
};

/// The declaration as this tree ships it.
pub const LIVE_VOICE_SOURCE: &str =
    include_str!("ui_assets/widgets/widget.disc-library.live-voice-chain.dzv3");

/// The identifier of the declaration.
pub const LIVE_VOICE_WIDGET_ID: &str = "widget.disc-library.live-voice-chain";

/// The node that carries the preset control.
const PRESET_NODE_ID: &str = "content.disc-library.live_voice_chain.preset";

/// The node that carries the reading.
const READOUT_NODE_ID: &str = "status.disc-library.live_voice_chain.readout";

/// The declaration the widget draws from.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn live_voice_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        design_widgets::parse_runtime(
            LIVE_VOICE_SOURCE,
            &design_widgets::WIDGET,
            design_widgets::WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the live voice chain declaration is unreadable: {error}"))
    })
}

/// Every field the declaration names, in the order the nodes declare them.
pub fn declared_fields(declaration: &Declaration) -> Vec<String> {
    let mut fields: Vec<String> = Vec::new();
    for node in &declaration.nodes {
        let Some(list) = node.properties.get("fields").and_then(Value::as_array) else {
            continue;
        };
        for field in list.iter().filter_map(Value::as_str) {
            if !fields.iter().any(|held| held == field) {
                fields.push(field.to_owned());
            }
        }
    }
    fields
}

/// The presets the declaration offers, in the order the control declares them.
pub fn declared_presets(declaration: &Declaration) -> Vec<&str> {
    declaration
        .node(PRESET_NODE_ID)
        .and_then(|node| node.properties.get("options"))
        .and_then(Value::as_array)
        .map(|options| options.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// The reading the declaration names, in the order the node declares them.
pub fn declared_reading(declaration: &Declaration) -> Vec<&str> {
    declaration
        .node(READOUT_NODE_ID)
        .and_then(|node| node.properties.get("fields"))
        .and_then(Value::as_array)
        .map(|fields| fields.iter().filter_map(Value::as_str).collect())
        .unwrap_or_default()
}

/// The live voice chain widget surface.
///
/// The surface holds the preset the user chose, the manual values that came
/// with it and the reading the chain produced.
pub struct LiveVoiceSurface {
    declaration: &'static Declaration,
    values: Map<String, Value>,
    report: Option<VoiceChainReport>,
}

impl LiveVoiceSurface {
    /// A surface over the preset the user chose.
    ///
    /// The preset is the base of every setting, and the manual values that
    /// came with it are held beside it.
    pub fn new(preset: VoicePreset) -> Self {
        let mut values = Map::new();
        values.insert(
            "voice_preset".to_owned(),
            Value::String(preset.name().to_owned()),
        );
        Self {
            declaration: live_voice_declaration(),
            values,
            report: None,
        }
    }

    /// Resolve panel hints from the same sparse overrides used by execution.
    pub fn defaults(values: &Value) -> Result<Value, String> {
        let fields = values.as_object().ok_or("Invalid voice settings")?;
        let preset = VoiceChainSettings::from_values(fields)?.preset;
        let mut surface = Self::new(preset);
        for &field in disc_library::live_voice_chain::FIELD_NAMES {
            if let Some(value) = fields.get(field) {
                surface.set_value(field, value.clone())?;
            }
        }
        let mut defaults = surface.settings()?.to_values();
        for field in ["track", "downmix", "format", "bitrate_kbps"] {
            if let Some(value) = fields.get(field) {
                defaults.insert(field.into(), value.clone());
            }
        }
        Ok(Value::Object(defaults))
    }

    /// The declaration the surface reads.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The preset the surface holds.
    pub fn preset(&self) -> VoicePreset {
        self.values
            .get("voice_preset")
            .and_then(Value::as_str)
            .and_then(VoicePreset::from_name)
            .unwrap_or(VoicePreset::Off)
    }

    /// Choose another preset.
    ///
    /// The manual values that came with the old preset are dropped, so the
    /// new preset is shown as it is and nothing of the old one is left over.
    pub fn choose_preset(&mut self, preset: VoicePreset) {
        self.report = None;
        self.values.clear();
        self.values.insert(
            "voice_preset".to_owned(),
            Value::String(preset.name().to_owned()),
        );
    }

    /// The value one field holds.
    pub fn value(&self, field: &str) -> Option<&Value> {
        self.values.get(field)
    }

    /// Set one manual value.
    ///
    /// A field the declaration does not name is refused, so the widget and
    /// the engine never disagree about what the chain takes.
    pub fn set_value(&mut self, field: &str, value: Value) -> Result<(), String> {
        if !disc_library::live_voice_chain::FIELD_NAMES.contains(&field) {
            return Err(format!("The voice chain has no field {field}"));
        }
        let mut proposed = self.values.clone();
        proposed.insert(field.to_owned(), value);
        VoiceChainSettings::from_values(&proposed)?;
        self.values = proposed;
        self.report = None;
        Ok(())
    }

    /// The settings the chain runs at: the preset with the manual values
    /// over it.
    pub fn settings(&self) -> Result<VoiceChainSettings, String> {
        VoiceChainSettings::from_values(&self.values)
    }

    /// The reading the chain produced.
    pub fn report(&self) -> Option<&VoiceChainReport> {
        self.report.as_ref()
    }

    /// Hold the reading the chain produced.
    pub fn hold_report(&mut self, report: VoiceChainReport) {
        self.report = Some(report);
    }

    /// Run the chain over a programme and hold the reading it produced.
    ///
    /// The chain is the one the surface holds, and the reading it produced
    /// travels back to the widget.
    pub fn run(&mut self, rate: u32, channels: usize, samples: &mut [f64]) -> Result<(), String> {
        let settings = self.settings()?;
        let mut chain = VoiceChain::new(rate, channels, &settings)?;
        self.report = None;
        chain.process_recording(samples)?;
        self.hold_report(chain.report().clone());
        Ok(())
    }

    /// The state the widget shows: the preset, the manual values and the
    /// reading.
    pub fn state(&self) -> Value {
        let reading = match &self.report {
            Some(report) => json!({
                "noise_floor_db": report.noise_floor_db,
                "noise_reduction_db": report.noise_reduction_db,
                "momentary_lufs": report.momentary_lufs,
                "short_term_lufs": report.short_term_lufs,
                "ride_db": report.ride_db,
                "limiter_db": report.limiter_db,
                "true_peak_dbtp": report.true_peak_dbtp,
                "limiter_peak_dbtp": report.limiter_peak_dbtp,
                "sibilance_db": report.sibilance_db,
            }),
            None => Value::Null,
        };
        json!({
            "preset": self.preset().name(),
            "values": Value::Object(self.values.clone()),
            "reading": reading,
        })
    }
}

