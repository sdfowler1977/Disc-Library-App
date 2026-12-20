//! The settings the sound editor and the caption surface read.
//!
//! A setting can come from four places and the highest one that holds a
//! value wins: the command line, the environment, the settings file and the
//! choice the window made. The built-in default is what every layer falls
//! back to, and the registry holds it, so a setting is named in one place.
//!
//! The layers are read in that order. A layer that holds a value the
//! setting cannot carry is refused with the reason: a broken setting is
//! reported, never quietly replaced by the layer below it.
//!
//! The environment names a setting by its own key with the product's prefix:
//! `audio.fade_curve` is `DISC_AUDIO_FADE_CURVE`. The settings file holds
//! the same key with its value after an equals sign. The window writes its
//! choice into the registry document the program keeps beside them.

use std::collections::BTreeMap;
use std::env;
use std::path::PathBuf;
use std::fs::{self, File};
use serde_json::{json, Value};

use crate::overrides::ExtraSettings;
use crate::settings_registry::{
    Origin, SettingValue, SettingsRegistry, AUDIO_FADE_CURVE_KEY, AUDIO_FADE_IN_KEY,
    AUDIO_FADE_OUT_KEY, AUDIO_LOUDNESS_TARGET_KEY, AUDIO_SILENCE_MINIMUM_KEY,
    AUDIO_SILENCE_THRESHOLD_KEY, CAPTIONS_FORMAT_KEY, CAPTIONS_FRAME_RATE_KEY, CAPTIONS_LAYOUT_KEY,
};

/// Where a value came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Layer {
    /// The command line or the served request named it.
    Cli,
    /// The environment named it.
    Env,
    /// The settings file named it.
    Config,
    /// The window named it.
    Gui,
    /// The value the registry ships with.
    Default,
}

impl Layer {
    /// The name the report and the window show.
    pub fn name(self) -> &'static str {
        match self {
            Layer::Cli => "command line",
            Layer::Env => "environment",
            Layer::Config => "settings file",
            Layer::Gui => "window",
            Layer::Default => "built-in default",
        }
    }
}

/// One setting: the value it holds and the layer the value came from.
#[derive(Clone, Debug, PartialEq)]
pub struct Setting {
    /// The value the setting holds, as text.
    pub value: String,
    /// The layer the value came from.
    pub layer: Layer,
}

impl Setting {
    /// The value as a number, when it is one.
    pub fn number(&self) -> Option<f64> {
        self.value.trim().parse::<f64>().ok()
    }
}

/// The settings the sound editor and the caption surface read.
///
/// The sources are read once and then held, so one edit reads the settings
/// once and every setting in it comes from the same state of the program.
pub struct Sources {
    /// The settings file.
    config: ExtraSettings,
    /// Valid saved choices in the shared Studio document.
    studio: BTreeMap<String, SettingValue>,
    /// The choices the window made.
    gui: BTreeMap<String, SettingValue>,
    /// The values the registry ships with.
    defaults: BTreeMap<String, SettingValue>,
}

/// The document the window's choices are kept in.
pub fn registry_path() -> PathBuf {
    crate::queue::home().join("settings-registry.json")
}

/// The feature keys shared by the command line, UI and served tools.
pub const FEATURE_KEYS: [&str; 9] = [
    AUDIO_FADE_CURVE_KEY, AUDIO_FADE_IN_KEY, AUDIO_FADE_OUT_KEY,
    AUDIO_LOUDNESS_TARGET_KEY, AUDIO_SILENCE_THRESHOLD_KEY, AUDIO_SILENCE_MINIMUM_KEY,
    CAPTIONS_FORMAT_KEY, CAPTIONS_FRAME_RATE_KEY, CAPTIONS_LAYOUT_KEY,
];

fn feature_key(key: &str) -> crate::disc::R<()> {
    if FEATURE_KEYS.contains(&key) { Ok(()) } else { Err(format!("{key} is not an audio or caption setting")) }
}

fn studio_path() -> PathBuf { crate::queue::home().join("studio.json") }

fn studio_choices(registry: &SettingsRegistry) -> BTreeMap<String, SettingValue> {
    let mut choices = BTreeMap::new();
    let Ok(text) = fs::read_to_string(studio_path()) else { return choices };
    let Ok(document) = serde_json::from_str::<Value>(&text) else { return choices };
    for &key in &FEATURE_KEYS {
        let Some(raw) = document.get("overrides").and_then(|v| v.get(key)) else { continue };
        let Some(descriptor) = registry.descriptor(key) else { continue };
        let Ok(value) = SettingValue::from_json(raw, descriptor.kind) else { continue };
        let mut check = SettingsRegistry::new();
        if check.set_user(key, value.clone()).is_ok() { choices.insert(key.to_owned(), value); }
    }
    choices
}

/// The registry document, with the window's choices carried into it.
///
/// A document the program cannot read is refused: the file is the window's
/// record, and a broken one is reported instead of quietly replaced by the
/// built-in defaults. A file that is not there yet is the first run.
fn feature_registry() -> crate::disc::R<SettingsRegistry> {
    let path = registry_path();
    let mut registry = if path.exists() {
        SettingsRegistry::load_file(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
    } else {
        SettingsRegistry::new()
    };
    for (key, value) in studio_choices(&registry) {
        let _ = registry.set_user(&key, value);
    }
    Ok(registry)
}

pub fn get_feature(key: &str) -> crate::disc::R<Value> {
    feature_key(key)?;
    let registry = feature_registry()?;
    registry.view(key).map(|view| crate::settings_registry::view_to_json(&view)).map_err(|e| e.to_string())
}

pub fn describe_features() -> crate::disc::R<Value> {
    let registry = feature_registry()?;
    Ok(Value::Array(FEATURE_KEYS.iter().filter_map(|key| registry.view(key).ok())
        .map(|view| crate::settings_registry::view_to_json(&view)).collect()))
}

/// Save one scoped value while preserving every unrelated Studio document key.
pub fn set_feature(key: &str, value: SettingValue) -> crate::disc::R<Value> {
    feature_key(key)?;
    if value.as_float().is_some_and(|number| !number.is_finite()) {
        return Err(format!("{key} requires a finite number"));
    }
    let mut registry = feature_registry()?;
    registry.set_user(key, value.clone()).map_err(|e| e.to_string())?;
    let path = studio_path();
    let dir = crate::queue::home();
    fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let lock = File::options().create(true).read(true).write(true).open(dir.join("studio.lock"))
        .map_err(|e| e.to_string())?;
    lock.lock().map_err(|e| e.to_string())?;
    let mut document = match fs::read_to_string(&path) {
        Ok(text) => serde_json::from_str::<Value>(&text).map_err(|e| format!("{}: {e}", path.display()))?,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => json!({}),
        Err(e) => return Err(format!("{}: {e}", path.display())),
    };
    let object = document.as_object_mut().ok_or("studio.json must hold an object")?;
    let overrides = object.entry("overrides").or_insert_with(|| json!({}));
    let overrides = overrides.as_object_mut().ok_or("studio.json overrides must hold an object")?;
    overrides.insert(key.to_owned(), value.to_json());
    crate::queue::save(&path, &document.to_string())?;
    registry.view(key).map(|view| crate::settings_registry::view_to_json(&view)).map_err(|e| e.to_string())
}

pub fn rpc(method: &str, args: &Value) -> crate::disc::R<Value> {
    match method {
        "settings.describe" => describe_features(),
        "settings.get" => get_feature(args["key"].as_str().ok_or("Provide a setting key")?),
        "settings.set" => {
            let key = args["key"].as_str().ok_or("Provide a setting key")?;
            feature_key(key)?;
            let descriptor = SettingsRegistry::new();
            let kind = descriptor.descriptor(key).ok_or("Unknown feature setting")?.kind;
            let raw = args.get("value").ok_or("Provide a setting value")?;
            let value = SettingValue::from_json(raw, kind).map_err(|e| e.to_string())?;
            set_feature(key, value)
        }
        _ => Err("Unknown feature settings method".into()),
    }
}

/// The environment variable a setting is named by.
pub fn env_name(key: &str) -> String {
    format!(
        "DISC_{}",
        key.replace(['.', '-'], "_").to_ascii_uppercase()
    )
}

impl Sources {
    /// Read the settings file and the window's choices.
    ///
    /// A registry document the program cannot read is refused here, so a
    /// broken settings file stops the request instead of silently replacing
    /// every value with the built-in default.
    pub fn load() -> crate::disc::R<Self> {
        let config = crate::queue::Config::load().extra;
        let path = registry_path();
        let registry = if path.exists() {
            SettingsRegistry::load_file(&path)
                .map_err(|e| format!("{}: {e}", path.display()))?
        } else {
            SettingsRegistry::new()
        };
        let studio = studio_choices(&registry);
        let mut gui = BTreeMap::new();
        let mut defaults = BTreeMap::new();
        for descriptor in registry.descriptors() {
            defaults.insert(descriptor.key.to_owned(), descriptor.default.clone());
            // Only the choice the user made in the window is the window's
            // layer; the rest of the registry is the program talking to
            // itself.
            if let Ok((value, Origin::UserOverride)) = registry.get_with_origin(descriptor.key) {
                gui.insert(descriptor.key.to_owned(), value);
            }
        }
        Ok(Sources {
            config,
            studio,
            gui,
            defaults,
        })
    }

    /// The value of a setting, and the layer it came from.
    ///
    /// The command line is read first and its value is taken as it is: the
    /// caller has already refused a value it cannot carry. Every other layer
    /// is checked, and a layer that holds a value the setting cannot carry
    /// is refused with the reason instead of being passed over.
    fn resolve(
        &self,
        key: &str,
        cli: Option<&str>,
        valid: &dyn Fn(&str) -> bool,
    ) -> crate::disc::R<Option<(String, Layer)>> {
        if let Some(value) = cli.map(str::trim).filter(|value| !value.is_empty()) {
            return Ok(Some((value.to_owned(), Layer::Cli)));
        }
        if let Ok(value) = env::var(env_name(key)) {
            let value = value.trim();
            if !value.is_empty() {
                if !valid(value) {
                    return Err(format!(
                        "{} holds {value:?}, which {key} cannot carry",
                        env_name(key)
                    ));
                }
                return Ok(Some((value.to_owned(), Layer::Env)));
            }
        }
        if let Some(value) = self.studio.get(key) {
            let text = match value {
                SettingValue::Text(text) => text.trim().to_owned(),
                other => other.as_float().map(number_text).unwrap_or_default(),
            };
            if !text.is_empty() {
                if !valid(&text) {
                    return Err(format!(
                        "studio.json holds {text:?} for {key}, which this setting cannot carry"
                    ));
                }
                return Ok(Some((text, Layer::Config)));
            }
        }
        if let Some(value) = self.config_value(key) {
            if !valid(&value) {
                return Err(format!(
                    "the settings file holds {value:?} for {key}, which this setting cannot carry"
                ));
            }
            return Ok(Some((value, Layer::Config)));
        }
        if let Some(value) = self.gui.get(key) {
            let text = match value {
                SettingValue::Text(text) => text.trim().to_owned(),
                other => match other.as_float() {
                    Some(number) => number_text(number),
                    None => String::new(),
                },
            };
            if !text.is_empty() {
                if !valid(&text) {
                    return Err(format!(
                        "the window holds {text:?} for {key}, which this setting cannot carry"
                    ));
                }
                return Ok(Some((text, Layer::Gui)));
            }
        }
        Ok(None)
    }

    /// The value of a setting that holds a name or a path.
    pub fn text(&self, key: &str, cli: Option<&str>) -> crate::disc::R<Setting> {
        self.text_checked(key, cli, &|_| true)
    }

    /// The value of a setting that holds a name or a path, when the name is
    /// one the setting can hold.
    pub fn text_checked(
        &self,
        key: &str,
        cli: Option<&str>,
        valid: &dyn Fn(&str) -> bool,
    ) -> crate::disc::R<Setting> {
        if let Some((value, layer)) = self.resolve(key, cli, valid)? {
            return Ok(Setting { value, layer });
        }
        let default = self
            .defaults
            .get(key)
            .and_then(|value| value.as_text())
            .unwrap_or_default();
        Ok(Setting {
            value: default.to_owned(),
            layer: Layer::Default,
        })
    }

    /// The value of a setting that holds a number.
    ///
    /// A layer that holds a value that is not a number is refused with the
    /// reason, so a setting that was written badly is reported instead of
    /// quietly falling back to the default.
    pub fn number(&self, key: &str, cli: Option<f64>) -> crate::disc::R<Option<Setting>> {
        if let Some(number) = cli {
            return Ok(Some(Setting {
                value: number_text(number),
                layer: Layer::Cli,
            }));
        }
        let number = |value: &str| value.trim().parse::<f64>().is_ok();
        if let Some((value, layer)) = self.resolve(key, None, &number)? {
            if let Ok(number) = value.trim().parse::<f64>() {
                return Ok(Some(Setting {
                    value: number_text(number),
                    layer,
                }));
            }
        }
        let default = self.defaults.get(key).and_then(|value| value.as_float());
        Ok(default.map(|value| Setting {
            value: number_text(value),
            layer: Layer::Default,
        }))
    }

    /// The value the settings file holds for a setting.
    fn config_value(&self, key: &str) -> Option<String> {
        let value = match key {
            AUDIO_FADE_CURVE_KEY => &self.config.audio_fade_curve,
            AUDIO_FADE_IN_KEY => &self.config.audio_fade_in_ms,
            AUDIO_FADE_OUT_KEY => &self.config.audio_fade_out_ms,
            AUDIO_LOUDNESS_TARGET_KEY => &self.config.audio_loudness_target_lufs,
            AUDIO_SILENCE_THRESHOLD_KEY => &self.config.audio_silence_threshold_dbfs,
            AUDIO_SILENCE_MINIMUM_KEY => &self.config.audio_silence_minimum_ms,
            CAPTIONS_FORMAT_KEY => &self.config.captions_format,
            CAPTIONS_FRAME_RATE_KEY => &self.config.captions_frame_rate,
            CAPTIONS_LAYOUT_KEY => &self.config.captions_layout,
            _ => return None,
        };
        let value = value.trim();
        (!value.is_empty()).then(|| value.to_owned())
    }
}

/// The text a number is written as.
fn number_text(number: f64) -> String {
    if number.is_finite() && number.fract() == 0.0 {
        format!("{}", number as i64)
    } else {
        format!("{number}")
    }
}

/// Keep the choice the window made, so the program reads it next time.
///
/// The choice is written into the registry document beside the settings
/// file. A value the setting cannot carry is refused with the reason and
/// nothing is written.
pub fn save_gui_choice(key: &str, value: &str) -> crate::disc::R<()> {
    feature_key(key)?;
    let registry = SettingsRegistry::new();
    let descriptor = registry
        .descriptor(key)
        .ok_or_else(|| format!("{key} is not a setting this program knows"))?;
    let parsed = match descriptor.kind {
        crate::settings_registry::ValueType::Text => SettingValue::Text(value.to_owned()),
        crate::settings_registry::ValueType::Float => SettingValue::Float(
            value
                .trim()
                .parse::<f64>()
                .map_err(|_| format!("{key} needs a number, not {value:?}"))?,
        ),
        crate::settings_registry::ValueType::Int => SettingValue::Int(
            value
                .trim()
                .parse::<i64>()
                .map_err(|_| format!("{key} needs a whole number, not {value:?}"))?,
        ),
        crate::settings_registry::ValueType::Bool => SettingValue::Bool(
            crate::overrides::parse_truthy(value),
        ),
    };
    set_feature(key, parsed).map(|_| ())
}
