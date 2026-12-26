//! Scenes, layers and their persistence.
//!
//! A scene is a canvas plus an ordered stack of layers - the first layer is
//! the backdrop, the last is on top, exactly like a studio mixer. There is no
//! serde derive in this crate, so scenes serialise through `serde_json`
//! values by hand, in the same defensive style the settings file uses:
//! required fields are refused when missing or broken, optional fields fall
//! back to their defaults, and unknown fields are ignored.

use serde_json::{json, Value};

use super::filters::{
    ChromaKey, ColorCorrection, ColorKey, FitMode, LayerBlendMode, LayerFilter, LumaKey,
    MaskBlendType, ToneMapMethod,
};
use super::super::frame::R;
use super::sources::SourceKind;
use crate::queue;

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

/// One layer of a scene: a source, where it sits, its blend/transform state,
/// and its ordered OBS-parity video filter chain.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub name: String,
    pub source: SourceSpec,
    pub transform: Transform,
    pub visible: bool,
    pub fit: FitMode,
    pub chroma_key: Option<ChromaKey>,
    pub color: Option<ColorCorrection>,
    pub opacity: f32,
    pub blend_mode: LayerBlendMode,
    pub rotation_degrees: f32,
    pub flip_horizontal: bool,
    pub flip_vertical: bool,
    pub locked: bool,
    pub filters: Vec<LayerFilter>,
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
            opacity: 1.0,
            blend_mode: LayerBlendMode::Normal,
            rotation_degrees: 0.0,
            flip_horizontal: false,
            flip_vertical: false,
            locked: false,
            filters: Vec::new(),
        }
    }

    pub fn validate(&self) -> R<()> {
        if self.transform.width == 0 || self.transform.height == 0 {
            return Err(format!("The layer '{}' has no extent", self.name));
        }
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(format!("The layer '{}' opacity must be between 0 and 1", self.name));
        }
        if !self.rotation_degrees.is_finite() {
            return Err(format!("The layer '{}' rotation must be finite", self.name));
        }
        if let Some(key) = &self.chroma_key {
            key.validate()?;
        }
        if let Some(color) = &self.color {
            color.validate()?;
        }
        for filter in &self.filters {
            filter.validate()?;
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
}

impl Scene {
    pub fn new(name: &str, width: u32, height: u32) -> Self {
        Self {
            name: name.into(),
            width,
            height,
            layers: Vec::new(),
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

    pub fn load_from(path: &std::path::Path) -> R<Self> {
        let text = std::fs::read_to_string(path)
            .map_err(|e| format!("Could not read the scene file: {e}"))?;
        let value: Value = serde_json::from_str(&text)
            .map_err(|e| format!("The scene file holds unreadable JSON: {e}"))?;
        Self::from_json(&value)
    }

    pub fn save(&self) -> R<()> {
        self.save_to(&Self::path())
    }

    pub fn save_to(&self, path: &std::path::Path) -> R<()> {
        let text = serde_json::to_string_pretty(&self.to_json())
            .map_err(|e| format!("Could not serialise the scenes: {e}"))?;
        std::fs::write(path, text).map_err(|e| format!("Could not save the scene file: {e}"))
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
        json!({
            "name": self.name,
            "width": self.width,
            "height": self.height,
            "layers": layers,
        })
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
            .ok_or(format!("The scene '{name}' holds no width"))? as u32;
        let height = value
            .get("height")
            .and_then(Value::as_u64)
            .ok_or(format!("The scene '{name}' holds no height"))? as u32;
        let layers = match value.get("layers").and_then(Value::as_array) {
            Some(array) => {
                let mut out = Vec::with_capacity(array.len());
                for layer_value in array {
                    out.push(Layer::from_json(layer_value, width, height)?);
                }
                out
            }
            None => Vec::new(),
        };
        let scene = Self {
            name,
            width,
            height,
            layers,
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
                "similarity": key.similarity,
                "smoothing": key.smoothing,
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
        let filters: Vec<Value> = self.filters.iter().map(layer_filter_to_json).collect();
        json!({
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
            "opacity": self.opacity,
            "blend_mode": self.blend_mode.name(),
            "rotation_degrees": self.rotation_degrees,
            "flip_horizontal": self.flip_horizontal,
            "flip_vertical": self.flip_vertical,
            "locked": self.locked,
            "filters": filters,
        })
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
                let color = {
                    let array = key_value
                        .get("color")
                        .and_then(Value::as_array)
                        .ok_or(format!("The layer '{name}' chroma key holds no colour"))?;
                    if array.len() != 4 {
                        return Err(format!("The layer '{name}' chroma key colour needs four channels"));
                    }
                    let mut out = [0u8; 4];
                    for (slot, channel) in out.iter_mut().zip(array.iter()) {
                        *slot = channel.as_u64().unwrap_or(0) as u8;
                    }
                    out
                };
                let similarity = key_value.get("similarity").and_then(Value::as_f64).unwrap_or(0.2) as f32;
                let smoothing = key_value.get("smoothing").and_then(Value::as_f64).unwrap_or(0.1) as f32;
                Some(ChromaKey {
                    color,
                    similarity,
                    smoothing,
                })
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
        let opacity = value.get("opacity").and_then(Value::as_f64).unwrap_or(1.0) as f32;
        let blend_mode = match value.get("blend_mode").and_then(Value::as_str) {
            Some(bm) => LayerBlendMode::parse(bm)
                .ok_or(format!("The layer '{name}' names an unknown blend_mode: {bm}"))?,
            None => LayerBlendMode::Normal,
        };
        let rotation_degrees = value
            .get("rotation_degrees")
            .and_then(Value::as_f64)
            .unwrap_or(0.0) as f32;
        let flip_horizontal = value
            .get("flip_horizontal")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let flip_vertical = value
            .get("flip_vertical")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let locked = value.get("locked").and_then(Value::as_bool).unwrap_or(false);
        let filters = match value.get("filters") {
            Some(Value::Array(items)) => {
                let mut parsed = Vec::with_capacity(items.len());
                for item in items {
                    parsed.push(layer_filter_from_json(item, &name)?);
                }
                parsed
            }
            Some(Value::Null) | None => Vec::new(),
            Some(_) => return Err(format!("The layer '{name}' filters field must be an array")),
        };
        let layer = Self {
            name,
            source: SourceSpec { kind, id },
            transform,
            visible,
            fit,
            chroma_key,
            color,
            opacity,
            blend_mode,
            rotation_degrees,
            flip_horizontal,
            flip_vertical,
            locked,
            filters,
        };
        layer.validate()?;
        Ok(layer)
    }
}

fn layer_filter_to_json(filter: &LayerFilter) -> Value {
    match filter {
        LayerFilter::ChromaKey {
            color,
            similarity,
            smoothness,
            spill,
            opacity,
        } => json!({
            "kind": "chroma_key",
            "color": color,
            "similarity": similarity,
            "smoothness": smoothness,
            "spill": spill,
            "opacity": opacity,
        }),
        LayerFilter::ColorKey(k) => json!({
            "kind": "color_key",
            "color": k.color,
            "similarity": k.similarity,
            "smoothness": k.smoothness,
            "opacity": k.opacity,
        }),
        LayerFilter::LumaKey(k) => json!({
            "kind": "luma_key",
            "luma_min": k.luma_min,
            "luma_min_smooth": k.luma_min_smooth,
            "luma_max": k.luma_max,
            "luma_max_smooth": k.luma_max_smooth,
        }),
        LayerFilter::ColorCorrection {
            brightness,
            contrast,
            saturation,
            gamma,
            hue_shift,
            opacity,
        } => json!({
            "kind": "color_correction",
            "brightness": brightness,
            "contrast": contrast,
            "saturation": saturation,
            "gamma": gamma,
            "hue_shift": hue_shift,
            "opacity": opacity,
        }),
        LayerFilter::ApplyLut { lut_path, amount } => json!({
            "kind": "apply_lut",
            "lut_path": lut_path,
            "amount": amount,
        }),
        LayerFilter::CropPad {
            left,
            top,
            right,
            bottom,
            pad_left,
            pad_top,
            pad_right,
            pad_bottom,
            fill_color,
        } => json!({
            "kind": "crop_pad",
            "left": left,
            "top": top,
            "right": right,
            "bottom": bottom,
            "pad_left": pad_left,
            "pad_top": pad_top,
            "pad_right": pad_right,
            "pad_bottom": pad_bottom,
            "fill_color": fill_color,
        }),
        LayerFilter::ScaleAspect {
            width,
            height,
            filter,
        } => json!({
            "kind": "scale_aspect",
            "width": width,
            "height": height,
            "filter": filter,
        }),
        LayerFilter::Sharpen { amount } => json!({
            "kind": "sharpen",
            "amount": amount,
        }),
        LayerFilter::Scroll {
            horizontal_speed,
            vertical_speed,
            loop_wrap,
        } => json!({
            "kind": "scroll",
            "horizontal_speed": horizontal_speed,
            "vertical_speed": vertical_speed,
            "loop_wrap": loop_wrap,
        }),
        LayerFilter::ImageMaskBlend {
            mode,
            mask_path,
            color,
            opacity,
        } => json!({
            "kind": "image_mask_blend",
            "mode": mode.name(),
            "mask_path": mask_path,
            "color": color,
            "opacity": opacity,
        }),
        LayerFilter::RenderDelay { delay_ms } => json!({
            "kind": "render_delay",
            "delay_ms": delay_ms,
        }),
        LayerFilter::HdrToneMapping {
            method,
            sdr_white_nits,
            hdr_peak_nits,
        } => json!({
            "kind": "hdr_tone_mapping",
            "method": method.name(),
            "sdr_white_nits": sdr_white_nits,
            "hdr_peak_nits": hdr_peak_nits,
        }),
    }
}

fn parse_bgra_array(value: &Value, default: [u8; 4]) -> [u8; 4] {
    let Some(arr) = value.as_array() else {
        return default;
    };
    if arr.len() != 4 {
        return default;
    }
    let mut out = default;
    for (slot, item) in out.iter_mut().zip(arr.iter()) {
        *slot = item.as_u64().unwrap_or(0).min(255) as u8;
    }
    out
}

fn layer_filter_from_json(v: &Value, layer_name: &str) -> R<LayerFilter> {
    let kind = v
        .get("kind")
        .and_then(Value::as_str)
        .ok_or_else(|| format!("The layer '{layer_name}' filter holds no kind"))?;
    let f32_or = |k: &str, d: f64| v.get(k).and_then(Value::as_f64).unwrap_or(d) as f32;
    let u32_or = |k: &str, d: u32| v.get(k).and_then(Value::as_u64).unwrap_or(u64::from(d)) as u32;
    let filter = match kind {
        "chroma_key" => LayerFilter::ChromaKey {
            color: v
                .get("color")
                .map(|c| parse_bgra_array(c, [0, 255, 0, 255]))
                .unwrap_or([0, 255, 0, 255]),
            similarity: f32_or("similarity", 0.2),
            smoothness: f32_or("smoothness", 0.1),
            spill: f32_or("spill", 0.1),
            opacity: f32_or("opacity", 1.0),
        },
        "color_key" => LayerFilter::ColorKey(ColorKey {
            color: v
                .get("color")
                .map(|c| parse_bgra_array(c, [0, 255, 0, 255]))
                .unwrap_or([0, 255, 0, 255]),
            similarity: f32_or("similarity", 0.2),
            smoothness: f32_or("smoothness", 0.1),
            opacity: f32_or("opacity", 1.0),
        }),
        "luma_key" => LayerFilter::LumaKey(LumaKey {
            luma_min: f32_or("luma_min", 0.0),
            luma_min_smooth: f32_or("luma_min_smooth", 0.0),
            luma_max: f32_or("luma_max", 1.0),
            luma_max_smooth: f32_or("luma_max_smooth", 0.0),
        }),
        "color_correction" => LayerFilter::ColorCorrection {
            brightness: f32_or("brightness", 0.0),
            contrast: f32_or("contrast", 1.0),
            saturation: f32_or("saturation", 1.0),
            gamma: f32_or("gamma", 1.0),
            hue_shift: f32_or("hue_shift", 0.0),
            opacity: f32_or("opacity", 1.0),
        },
        "apply_lut" => LayerFilter::ApplyLut {
            lut_path: v
                .get("lut_path")
                .and_then(Value::as_str)
                .unwrap_or("")
                .to_owned(),
            amount: f32_or("amount", 1.0),
        },
        "crop_pad" => LayerFilter::CropPad {
            left: u32_or("left", 0),
            top: u32_or("top", 0),
            right: u32_or("right", 0),
            bottom: u32_or("bottom", 0),
            pad_left: u32_or("pad_left", 0),
            pad_top: u32_or("pad_top", 0),
            pad_right: u32_or("pad_right", 0),
            pad_bottom: u32_or("pad_bottom", 0),
            fill_color: v
                .get("fill_color")
                .map(|c| parse_bgra_array(c, [0, 0, 0, 255]))
                .unwrap_or([0, 0, 0, 255]),
        },
        "scale_aspect" => LayerFilter::ScaleAspect {
            width: u32_or("width", 1920),
            height: u32_or("height", 1080),
            filter: v
                .get("filter")
                .and_then(Value::as_str)
                .unwrap_or("bicubic")
                .to_owned(),
        },
        "sharpen" => LayerFilter::Sharpen {
            amount: f32_or("amount", 0.25),
        },
        "scroll" => LayerFilter::Scroll {
            horizontal_speed: f32_or("horizontal_speed", 0.0),
            vertical_speed: f32_or("vertical_speed", 0.0),
            loop_wrap: v.get("loop_wrap").and_then(Value::as_bool).unwrap_or(true),
        },
        "image_mask_blend" => {
            let mode_name = v
                .get("mode")
                .and_then(Value::as_str)
                .unwrap_or("alpha_color");
            let mode = MaskBlendType::parse(mode_name).ok_or_else(|| {
                format!("The layer '{layer_name}' image_mask_blend has unknown mode '{mode_name}'")
            })?;
            LayerFilter::ImageMaskBlend {
                mode,
                mask_path: v
                    .get("mask_path")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_owned(),
                color: v
                    .get("color")
                    .map(|c| parse_bgra_array(c, [255, 255, 255, 255]))
                    .unwrap_or([255, 255, 255, 255]),
                opacity: f32_or("opacity", 1.0),
            }
        }
        "render_delay" => LayerFilter::RenderDelay {
            delay_ms: u32_or("delay_ms", 0),
        },
        "hdr_tone_mapping" => {
            let mname = v.get("method").and_then(Value::as_str).unwrap_or("reinhard");
            let method = ToneMapMethod::parse(mname).ok_or_else(|| {
                format!("The layer '{layer_name}' hdr_tone_mapping has unknown method '{mname}'")
            })?;
            LayerFilter::HdrToneMapping {
                method,
                sdr_white_nits: f32_or("sdr_white_nits", 203.0),
                hdr_peak_nits: f32_or("hdr_peak_nits", 1000.0),
            }
        }
        other => {
            return Err(format!(
                "The layer '{layer_name}' names an unknown filter kind: {other}"
            ))
        }
    };
    filter.validate()?;
    Ok(filter)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn temp_path(tag: &str) -> PathBuf {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SEQ: AtomicU64 = AtomicU64::new(0);
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        std::env::temp_dir().join(format!(
            "disc_capture_scene_test-{tag}-{}-{}-{}",
            std::process::id(),
            nonce,
            SEQ.fetch_add(1, Ordering::Relaxed)
        ))
    }

    fn sample_set() -> SceneSet {
        let mut set = SceneSet::default_set();
        let source = SourceSpec {
            kind: SourceKind::Camera,
            id: "camera:0".into(),
        };
        let mut layer = Layer::full_canvas("Camera", source, 1_920, 1_080);
        layer.chroma_key = Some(ChromaKey::default());
        layer.color = Some(ColorCorrection {
            brightness: 0.1,
            contrast: 1.1,
            gamma: 0.95,
            saturation: 1.2,
        });
        let overlay = SourceSpec {
            kind: SourceKind::Color,
            id: "banner".into(),
        };
        let mut overlay_layer = Layer::full_canvas("Banner", overlay, 640, 120);
        overlay_layer.transform = Transform {
            x: 100,
            y: -40,
            width: 640,
            height: 120,
        };
        overlay_layer.visible = false;
        overlay_layer.fit = FitMode::Fill;
        set.scenes[0].layers.push(layer);
        set.scenes[0].layers.push(overlay_layer);
        let mut second = Scene::new("Stream", 1_280, 720);
        second.layers.push(Layer::full_canvas(
            "Screen",
            SourceSpec {
                kind: SourceKind::Screen,
                id: "screen".into(),
            },
            1_280,
            720,
        ));
        set.scenes.push(second);
        set.active = 1;
        set
    }

    #[test]
    fn default_set_is_one_empty_scene() {
        let set = SceneSet::default_set();
        assert_eq!(set.scenes.len(), 1);
        assert_eq!(set.active, 0);
        assert_eq!(set.scenes[0].name, "Untitled");
        assert_eq!(set.scenes[0].layers.len(), 0);
        assert!(set.validate().is_ok());
        assert!(set.active_scene().is_some());
    }

    #[test]
    fn scene_validation_refuses_unhonourable_canvases() {
        let mut scene = Scene::new("Broken", 1_921, 1_080);
        assert!(scene.validate().is_err(), "odd width must be refused");
        scene.width = 1_920;
        scene.height = 8;
        assert!(scene.validate().is_ok(), "small even canvas is valid");
        scene.height = 1_080;
        scene.layers.push(Layer::full_canvas(
            "Tiny",
            SourceSpec {
                kind: SourceKind::Color,
                id: "c".into(),
            },
            0,
            1_080,
        ));
        assert!(scene.validate().is_err(), "zero-width layer must be refused");
        let mut set = SceneSet::default_set();
        set.active = 3;
        assert!(set.validate().is_err(), "dangling active index must be refused");
        set.active = 0;
        set.scenes.push(Scene::new("Untitled", 640, 480));
        assert!(set.validate().is_err(), "duplicate scene names must be refused");
    }

    #[test]
    fn scene_json_round_trips_every_field() {
        let set = sample_set();
        assert!(set.validate().is_ok());
        let json = set.to_json();
        let restored = SceneSet::from_json(&json).unwrap();
        assert_eq!(restored, set);
        // The filters survive: the camera layer keeps its key and correction.
        let camera = &restored.scenes[0].layers[0];
        assert_eq!(camera.chroma_key, Some(ChromaKey::default()));
        assert_eq!(camera.color, Some(ColorCorrection {
            brightness: 0.1,
            contrast: 1.1,
            gamma: 0.95,
            saturation: 1.2,
        }));
        assert!(!restored.scenes[0].layers[1].visible);
        assert_eq!(restored.scenes[0].layers[1].transform.y, -40);
        assert_eq!(restored.active, 1);
    }

    #[test]
    fn scene_file_round_trips_through_disk() {
        let path = temp_path("disk");
        let set = sample_set();
        set.save_to(&path).unwrap();
        let restored = SceneSet::load_from(&path).unwrap();
        assert_eq!(restored, set);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn scene_files_refuse_garbage_loudly() {
        let path = temp_path("garbage");
        std::fs::write(&path, "not json at all").unwrap();
        let err = SceneSet::load_from(&path).unwrap_err();
        assert!(err.contains("unreadable JSON"), "{err}");

        std::fs::write(&path, "{\"version\": 1, \"scenes\": []}").unwrap();
        let err = SceneSet::load_from(&path).unwrap_err();
        assert!(err.contains("no scenes"), "{err}");

        std::fs::write(
            &path,
            r#"{"version": 2, "active": 0, "scenes": [{"name": "x", "width": 64, "height": 64, "layers": []}]}"#,
        )
        .unwrap();
        let err = SceneSet::load_from(&path).unwrap_err();
        assert!(err.contains("The scene file holds version"), "{err}");
        assert!(err.contains("expected 1"), "{err}");

        std::fs::write(
            &path,
            r#"{"version": 1, "active": 0, "scenes": [{"width": 64, "height": 64, "layers": []}]}"#,
        )
        .unwrap();
        let err = SceneSet::load_from(&path).unwrap_err();
        assert!(err.contains("no name"), "{err}");

        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn layer_files_refuse_unknown_sources_and_bad_filters() {
        let mut set = SceneSet::default_set();
        set.scenes[0].layers.push(Layer::full_canvas(
            "Ghost",
            SourceSpec {
                kind: SourceKind::MediaFile,
                id: "movie.mkv".into(),
            },
            64,
            64,
        ));
        let json = set.to_json();
        // Corrupt the source kind by hand.
        let mut corrupted = serde_json::from_str::<Value>(&json.to_string()).unwrap();
        corrupted["scenes"][0]["layers"][0]["source"]["kind"] = serde_json::json!("hologram");
        let err = SceneSet::from_json(&corrupted).unwrap_err();
        assert!(err.contains("unknown source"), "{err}");

        // A missing source kind is refused too.
        let mut no_kind = serde_json::from_str::<Value>(&set.to_json().to_string()).unwrap();
        no_kind["scenes"][0]["layers"][0]["source"] = serde_json::json!({"id": "x"});
        assert!(SceneSet::from_json(&no_kind).is_err());

        // Out-of-range filter values are refused on load.
        let mut bad_key = serde_json::from_str::<Value>(&set.to_json().to_string()).unwrap();
        bad_key["scenes"][0]["layers"][0]["chroma_key"] =
            serde_json::json!({"color": [0, 255, 0, 255], "similarity": 4.0, "smoothing": 0.1});
        assert!(SceneSet::from_json(&bad_key).is_err());
    }

    #[test]
    fn optional_layer_fields_fall_back_to_defaults() {
        // A minimal layer object: only the source kind is required.
        let value = json!({
            "version": 1,
            "active": 0,
            "scenes": [{
                "name": "Minimal",
                "width": 64,
                "height": 64,
                "layers": [{
                    "source": {"kind": "color", "id": "c"}
                }]
            }]
        });
        let set = SceneSet::from_json(&value).unwrap();
        let layer = &set.scenes[0].layers[0];
        assert_eq!(layer.name, "Layer");
        assert!(layer.visible);
        assert_eq!(layer.fit, FitMode::Fit);
        assert_eq!(layer.transform.width, 64, "a missing box covers the canvas");
        assert_eq!(layer.transform.height, 64);
        assert!(layer.chroma_key.is_none());
        assert!(layer.color.is_none());
        assert!(set.validate().is_ok());
    }

    #[test]
    fn scenes_path_lives_in_the_data_folder() {
        let path = SceneSet::path();
        assert!(path.ends_with("capture-scenes"));
        assert_eq!(path.parent().unwrap(), queue::home().as_path());
    }
}
