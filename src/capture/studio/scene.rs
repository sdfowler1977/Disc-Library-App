//! Scenes, layers and their persistence.
//!
//! A scene is a canvas plus an ordered stack of layers - the first layer is
//! the backdrop, the last is on top, exactly like a studio mixer. There is no
//! serde derive in this crate, so scenes serialise through `serde_json`
//! values by hand, in the same defensive style the settings file uses:
//! required fields are refused when missing or broken, optional fields fall
//! back to their defaults, and unknown fields are ignored.

use serde_json::{json, Value};

use super::filters::{ChromaKey, ColorCorrection, FitMode};
use super::super::frame::R;
use super::sources::SourceKind;
use crate::queue;
use disc_library::chroma_key::{KeySpace, MattePreview, SpillMode};

/// Where a layer sits on the scene canvas.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Transform {
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

/// Which input a layer reads: a source kind plus the registry id it resolves
/// through ("screen", "camera:0", "sdi:0" or a custom registered id).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SourceSpec {
    pub kind: SourceKind,
    pub id: String,
}

/// One layer of a scene: a source, where it sits, and its filters.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub name: String,
    pub source: SourceSpec,
    pub transform: Transform,
    pub visible: bool,
    pub fit: FitMode,
    pub chroma_key: Option<ChromaKey>,
    pub color: Option<ColorCorrection>,
    /// How the layer is laid over the layers below it, by the name the
    /// compositor module writes ("normal", "add", "multiply", ...).
    pub blend_mode: String,
    /// The share of the layer that is drawn, from 0 to 1.
    pub opacity: f32,
    /// The turn of the layer about its centre, in degrees.
    pub rotation: f32,
    /// The filter chain the layer's picture passes through before it is
    /// placed: luma keys, 3D LUTs, crop and pad, sharpen, scale.
    pub filters: Vec<crate::studio_compositor::Filter>,
}

impl Layer {
    /// A layer covering its scene's canvas, reading the given source.
    pub fn full_canvas(name: &str, source: SourceSpec, width: u32, height: u32) -> Self {
        Self {
            name: name.into(),
            source,
            transform: Transform {
                x: 0,
                y: 0,
                width,
                height,
            },
            visible: true,
            fit: FitMode::Fit,
            chroma_key: None,
            color: None,
            blend_mode: crate::studio_compositor::BlendMode::Normal.name().to_string(),
            opacity: 1.0,
            rotation: 0.0,
            filters: Vec::new(),
        }
    }

    pub fn validate(&self) -> R<()> {
        if self.transform.width == 0 || self.transform.height == 0 {
            return Err(format!("The layer '{}' has no extent", self.name));
        }
        if crate::studio_compositor::BlendMode::parse(&self.blend_mode).is_none() {
            return Err(format!(
                "The layer '{}' names an unknown blend: {}",
                self.name, self.blend_mode
            ));
        }
        if !self.opacity.is_finite() || self.opacity < 0.0 || self.opacity > 1.0 {
            return Err(format!(
                "The layer '{}' opacity is outside 0 to 1",
                self.name
            ));
        }
        if !self.rotation.is_finite() {
            return Err(format!("The layer '{}' rotation is not a number", self.name));
        }
        if let Some(key) = &self.chroma_key {
            key.validate()?;
        }
        if let Some(color) = &self.color {
            color.validate()?;
        }
        Ok(())
    }
}

/// A scene: a canvas and the layer stack drawn bottom-to-top over it.
#[derive(Clone, Debug, PartialEq)]
pub struct Scene {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub layers: Vec<Layer>,
    /// Sparse destination settings. Assets are opened only on a take or preview.
    pub transition_override: Option<Value>,
}

impl Scene {
    pub fn new(name: &str, width: u32, height: u32) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            layers: Vec::new(),
            transition_override: None,
        }
    }

    pub fn validate(&self) -> R<()> {
        if self.width == 0 || self.height == 0 {
            return Err(format!("The scene '{}' has no canvas", self.name));
        }
        if self.width % 2 != 0 || self.height % 2 != 0 {
            return Err(format!(
                "The scene '{}' canvas must have even extents, got {}x{}",
                self.name, self.width, self.height
            ));
        }
        for layer in &self.layers {
            layer.validate()?;
        }
        Ok(())
    }
}

/// The persisted scene collection: every scene and which one is live.
#[derive(Clone, Debug, PartialEq)]
pub struct SceneSet {
    pub scenes: Vec<Scene>,
    pub active: usize,
}

impl SceneSet {
    /// The starting collection: one empty scene at 1080p, like a fresh studio.
    pub fn default_set() -> Self {
        Self {
            scenes: vec![Scene::new("Untitled", 1_920, 1_080)],
            active: 0,
        }
    }

    pub fn active_scene(&self) -> Option<&Scene> {
        self.scenes.get(self.active)
    }

    pub fn active_scene_mut(&mut self) -> Option<&mut Scene> {
        self.scenes.get_mut(self.active)
    }

    pub fn validate(&self) -> R<()> {
        if self.scenes.is_empty() {
            return Err("The scene set holds no scenes".into());
        }
        if self.active >= self.scenes.len() {
            return Err("The active scene index is out of range".into());
        }
        for scene in &self.scenes {
            scene.validate()?;
        }
        let mut names: Vec<&str> = Vec::new();
        for scene in &self.scenes {
            if names.contains(&scene.name.as_str()) {
                return Err(format!("Two scenes are named '{}'", scene.name));
            }
            names.push(&scene.name);
        }
        Ok(())
    }

    // -- persistence -------------------------------------------------------

    /// The file the scene collection lives in inside the data folder.
    pub fn path() -> std::path::PathBuf {
        queue::home().join("capture-scenes")
    }

    pub fn load() -> R<Self> {
        Self::load_from(&Self::path())
    }

    /// The collection a session starts from: the persisted file when it is
    /// there, and the starting collection when the file does not exist yet. A
    /// file that exists but cannot be read is refused with its real reason, so
    /// corruption is never silently replaced by a fresh studio.
    pub fn load_or_default() -> R<Self> {
        let path = Self::path();
        match std::fs::read_to_string(&path) {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Self::default_set()),
            Err(e) => Err(format!("Could not read the scene file: {e}")),
            Ok(text) => Self::parse(&text),
        }
    }

    pub fn load_from(path: &std::path::Path) -> R<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Could not read the scene file: {e}"))?;
        Self::parse(&text)
    }

    fn parse(text: &str) -> R<Self> {
        let value: Value = serde_json::from_str(text)
            .map_err(|e| format!("The scene file holds unreadable JSON: {e}"))?;
        Self::from_json(&value)
    }

    pub fn save(&self) -> R<()> {
        self.save_to(&Self::path())
    }

    pub fn save_to(&self, path: &std::path::Path) -> R<()> {
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|e| format!("Could not serialise the scenes: {e}"))?;
        disc_library::scene_collections::write_atomic(path, &text)
            .map_err(|e| format!("Could not save the scene file: {e}"))
    }

    pub fn to_json(&self) -> Value {
        let scenes: Vec<Value> = self.scenes.iter().map(Scene::to_json).collect();
        json!({
            "version": 1,
            "active": self.active,
            "scenes": scenes,
        })
    }

    pub fn from_json(value: &Value) -> R<Self> {
        let version = value.get("version").and_then(Value::as_u64).unwrap_or(1);
        if version != 1 {
            return Err(format!("The scene file holds version {version}, expected 1"));
        }
        let scenes_value = value
            .get("scenes")
            .and_then(Value::as_array)
            .ok_or("The scene file holds no scene list")?;
        if scenes_value.is_empty() {
            return Err("The scene file holds no scenes".into());
        }
        let mut scenes = Vec::with_capacity(scenes_value.len());
        for scene_value in scenes_value {
            scenes.push(Scene::from_json(scene_value)?);
        }
        let active = value.get("active").and_then(Value::as_u64).unwrap_or(0) as usize;
        if active >= scenes.len() {
            return Err("The scene file points at a missing active scene".into());
        }
        Ok(Self { scenes, active })
    }
}

impl Scene {
    pub fn to_json(&self) -> Value {
        let layers: Vec<Value> = self.layers.iter().map(Layer::to_json).collect();
        let mut scene = json!({
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "layers": layers,
        });
        if let Some(settings) = &self.transition_override {
            scene["transition_override"] = settings.clone();
        }
        scene
    }

    pub fn from_json(value: &Value) -> R<Self> {
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
            .ok_or("A scene holds no name")?
            .to_owned();
        let width = value
            .get("width")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(format!("The scene '{name}' holds no valid width"))?;
        let height = value
            .get("height")
            .and_then(Value::as_u64)
            .and_then(|n| u32::try_from(n).ok())
            .ok_or(format!("The scene '{name}' holds no valid height"))?;
        let layers = match value.get("layers") {
            Some(Value::Array(array)) => {
                let mut out = Vec::with_capacity(array.len());
                for layer_value in array {
                    out.push(Layer::from_json(layer_value, width, height)?);
                }
                out
            }
            None | Some(Value::Null) => Vec::new(),
            Some(_) => return Err(format!("The scene '{name}' layers must be an array")),
        };
        let scene = Self {
            name,
            width,
            height,
            layers,
            transition_override: value.get("transition_override").filter(|v| !v.is_null()).cloned(),
        };
        scene.validate()?;
        Ok(scene)
    }
}

impl Layer {
    pub fn to_json(&self) -> Value {
        let chroma_key = self.chroma_key.as_ref().map(|key| {
            json!({
                "color": key.color,
                "colours": key.colours,
                "space": key.space.key(),
                "similarity": key.similarity,
                "smoothing": key.smoothing,
                "invert": key.invert,
                "clip_black": key.clip_black,
                "clip_white": key.clip_white,
                "shadow": key.shadow,
                "highlight": key.highlight,
                "choke": key.choke,
                "feather": key.feather,
                "spill_mode": key.spill_mode.key(),
                "spill_strength": key.spill_strength,
                "preview": key.preview.key(),
                "workers": key.workers,
            })
        });
        let color = self.color.as_ref().map(|cc| {
            json!({
                "brightness": cc.brightness,
                "contrast": cc.contrast,
                "gamma": cc.gamma,
                "saturation": cc.saturation,
            })
        });
        let mut out = json!({
            "name": self.name,
            "source": {
                "kind": self.source.kind.name(),
                "id": self.source.id,
            },
            "x": self.transform.x,
            "y": self.transform.y,
            "width": self.transform.width,
            "height": self.transform.height,
            "visible": self.visible,
            "fit": self.fit.name(),
            "chroma_key": chroma_key,
            "color": color,
        });
        if self.blend_mode != crate::studio_compositor::BlendMode::Normal.name() {
            out["blend_mode"] = json!(self.blend_mode);
        }
        if self.opacity != 1.0 {
            out["opacity"] = json!(self.opacity);
        }
        if self.rotation != 0.0 {
            out["rotation"] = json!(self.rotation);
        }
        if !self.filters.is_empty() {
            out["filters"] = Value::Array(
                self.filters
                    .iter()
                    .map(crate::studio_compositor::filter_to_json)
                    .collect(),
            );
        }
        out
    }

    pub fn from_json(value: &Value, canvas_width: u32, canvas_height: u32) -> R<Self> {
        let name = value
            .get("name")
            .and_then(Value::as_str)
            .filter(|n| !n.trim().is_empty())
            .unwrap_or("Layer")
            .to_owned();
        let kind_name = value
            .pointer("/source/kind")
            .and_then(Value::as_str)
            .ok_or(format!("The layer '{name}' names no source kind"))?;
        let kind =
            SourceKind::parse(kind_name).ok_or(format!("The layer '{name}' names an unknown source: {kind_name}"))?;
        let id = value
            .pointer("/source/id")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        let u64_field = |key: &str, default: u32| -> R<u32> {
            match value.get(key).and_then(Value::as_u64) {
                Some(n) if n <= u64::from(u32::MAX) => Ok(n as u32),
                Some(_) => Err(format!("The layer '{name}' field {key} is too large")),
                None => Ok(default),
            }
        };
        let i64_field = |key: &str, default: i32| -> R<i32> {
            match value.get(key).and_then(Value::as_i64) {
                Some(n) if n >= i64::from(i32::MIN) && n <= i64::from(i32::MAX) => Ok(n as i32),
                Some(_) => Err(format!("The layer '{name}' field {key} is out of range")),
                None => Ok(default),
            }
        };
        let transform = Transform {
            x: i64_field("x", 0)?,
            y: i64_field("y", 0)?,
            width: u64_field("width", canvas_width)?,
            height: u64_field("height", canvas_height)?,
        };
        let visible = value.get("visible").and_then(Value::as_bool).unwrap_or(true);
        let fit = match value.get("fit").and_then(Value::as_str) {
            Some(fit_name) => {
                FitMode::parse(fit_name).ok_or(format!("The layer '{name}' names an unknown fit: {fit_name}"))?
            }
            None => FitMode::default(),
        };
        let chroma_key = match value.get("chroma_key") {
            Some(Value::Null) | None => None,
            Some(key_value) => {
                let colour_array = |entry: &Value| -> R<[u8; 4]> {
                    let array = entry
                        .as_array()
                        .ok_or(format!("The layer '{name}' chroma key colour needs four channels"))?;
                    if array.len() != 4 {
                        return Err(format!(
                            "The layer '{name}' chroma key colour needs four channels"
                        ));
                    }
                    let mut out = [0u8; 4];
                    for (index, (slot, channel)) in out.iter_mut().zip(array.iter()).enumerate() {
                        let byte = channel
                            .as_u64()
                            .and_then(|n| u8::try_from(n).ok())
                            .ok_or_else(|| {
                                format!(
                                    "The layer '{name}' chroma key colour channel {index} must be an integer from 0 to 255, got {channel}"
                                )
                            })?;
                        *slot = byte;
                    }
                    Ok(out)
                };
                let color = colour_array(
                    key_value
                        .get("color")
                        .ok_or(format!("The layer '{name}' chroma key holds no colour"))?,
                )?;
                let colours = match key_value.get("colours") {
                    Some(Value::Null) | None => Vec::new(),
                    Some(list) => {
                        let entries = list.as_array().ok_or(format!(
                            "The layer '{name}' chroma key colours must be a list"
                        ))?;
                        if entries.is_empty() {
                            Vec::new()
                        } else {
                            let bytes = u64::try_from(
                                entries
                                    .len()
                                    .checked_mul(std::mem::size_of::<[u8; 4]>())
                                    .ok_or_else(|| {
                                        format!(
                                            "The layer '{name}' chroma key colours list byte size overflows"
                                        )
                                    })?,
                            )
                            .map_err(|_| {
                                format!(
                                    "The layer '{name}' chroma key colours list byte size overflows"
                                )
                            })?;
                            let policy = disc_library::memory_budget::shared_system_policy();
                            let _lease = disc_library::memory_budget::reserve_dispatch(
                                &policy, bytes, None,
                            )
                            .map_err(|err| {
                                format!(
                                    "The layer '{name}' chroma key colours ({} entries, {bytes} bytes) requires {bytes} bytes under the {} memory policy: {err}",
                                    entries.len(),
                                    policy.mode.label()
                                )
                            })?;
                            let mut out = Vec::new();
                            out.try_reserve_exact(entries.len()).map_err(|err| {
                                format!(
                                    "The layer '{name}' chroma key could not allocate colours list: {err}"
                                )
                            })?;
                            for entry in entries {
                                out.push(colour_array(entry)?);
                            }
                            out
                        }
                    }
                };
                let mut key = ChromaKey {
                    color,
                    colours,
                    ..ChromaKey::default()
                };
                let optional = |field: &str| key_value.get(field).filter(|item| !item.is_null());
                let share = |field: &str, slot: &mut f32| -> R<()> {
                    match optional(field) {
                        Some(number) => {
                            *slot = number.as_f64().ok_or(format!(
                                "The layer '{name}' chroma key {field} must be a number"
                            ))? as f32;
                        }
                        None => {}
                    }
                    Ok(())
                };
                let count = |field: &str, slot: &mut usize| -> R<()> {
                    match optional(field) {
                        Some(number) => {
                            *slot = number.as_u64().ok_or(format!(
                                "The layer '{name}' chroma key {field} must be a whole number"
                            ))? as usize;
                        }
                        None => {}
                    }
                    Ok(())
                };
                let flag = |field: &str, slot: &mut bool| -> R<()> {
                    match optional(field) {
                        Some(state) => {
                            *slot = state.as_bool().ok_or(format!(
                                "The layer '{name}' chroma key {field} must be a switch"
                            ))?;
                        }
                        None => {}
                    }
                    Ok(())
                };
                let space = |field: &str, slot: &mut KeySpace| -> R<()> {
                    match optional(field) {
                        Some(text) => {
                            let text = text.as_str().ok_or(format!(
                                "The layer '{name}' chroma key {field} must be text"
                            ))?;
                            *slot = KeySpace::parse(text)
                                .map_err(|error| format!("The layer '{name}' chroma key: {error}"))?;
                        }
                        None => {}
                    }
                    Ok(())
                };
                let spill_mode = |field: &str, slot: &mut SpillMode| -> R<()> {
                    match optional(field) {
                        Some(text) => {
                            let text = text.as_str().ok_or(format!(
                                "The layer '{name}' chroma key {field} must be text"
                            ))?;
                            *slot = SpillMode::parse(text).map_err(|error| {
                                format!("The layer '{name}' chroma key: {error}")
                            })?;
                        }
                        None => {}
                    }
                    Ok(())
                };
                let preview = |field: &str, slot: &mut MattePreview| -> R<()> {
                    match optional(field) {
                        Some(text) => {
                            let text = text.as_str().ok_or(format!(
                                "The layer '{name}' chroma key {field} must be text"
                            ))?;
                            *slot = MattePreview::parse(text).map_err(|error| {
                                format!("The layer '{name}' chroma key: {error}")
                            })?;
                        }
                        None => {}
                    }
                    Ok(())
                };
                share("similarity", &mut key.similarity)?;
                share("smoothing", &mut key.smoothing)?;
                share("clip_black", &mut key.clip_black)?;
                share("clip_white", &mut key.clip_white)?;
                share("shadow", &mut key.shadow)?;
                share("highlight", &mut key.highlight)?;
                share("choke", &mut key.choke)?;
                share("feather", &mut key.feather)?;
                share("spill_strength", &mut key.spill_strength)?;
                count("workers", &mut key.workers)?;
                flag("invert", &mut key.invert)?;
                space("space", &mut key.space)?;
                spill_mode("spill_mode", &mut key.spill_mode)?;
                preview("preview", &mut key.preview)?;
                Some(key)
            }
        };
        let color = match value.get("color") {
            Some(Value::Null) | None => None,
            Some(cc_value) => {
                let f32_field = |key: &str, default: f64| -> f32 {
                    cc_value.get(key).and_then(Value::as_f64).unwrap_or(default) as f32
                };
                Some(ColorCorrection {
                    brightness: f32_field("brightness", 0.0),
                    contrast: f32_field("contrast", 1.0),
                    gamma: f32_field("gamma", 1.0),
                    saturation: f32_field("saturation", 1.0),
                })
            }
        };
        let blend_mode = match value.get("blend_mode") {
            Some(Value::Null) | None => {
                crate::studio_compositor::BlendMode::Normal.name().to_string()
            }
            Some(blend_value) => {
                let blend_name = blend_value
                    .as_str()
                    .ok_or(format!("The layer '{name}' blend mode is not a name"))?;
                if crate::studio_compositor::BlendMode::parse(blend_name).is_none() {
                    return Err(format!(
                        "The layer '{name}' names an unknown blend: {blend_name}"
                    ));
                }
                blend_name.to_string()
            }
        };
        let opacity = match value.get("opacity") {
            Some(Value::Null) | None => 1.0,
            Some(opacity_value) => opacity_value
                .as_f64()
                .ok_or(format!("The layer '{name}' opacity is not a number"))?
                as f32,
        };
        let rotation = match value.get("rotation") {
            Some(Value::Null) | None => 0.0,
            Some(rotation_value) => rotation_value
                .as_f64()
                .ok_or(format!("The layer '{name}' rotation is not a number"))?
                as f32,
        };
        let filters = match value.get("filters") {
            Some(Value::Array(array)) => {
                let mut out = Vec::with_capacity(array.len());
                for filter_value in array {
                    out.push(crate::studio_compositor::filter_from_json(filter_value)?);
                }
                out
            }
            Some(Value::Null) | None => Vec::new(),
            Some(_) => return Err(format!("The layer '{name}' filters must be an array")),
        };
        let layer = Self {
            name,
            source: SourceSpec { kind, id },
            transform,
            visible,
            fit,
            chroma_key,
            color,
            blend_mode,
            opacity,
            rotation,
            filters,
        };
        layer.validate()?;
        Ok(layer)
    }
}

