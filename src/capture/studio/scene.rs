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
    BlendMode, Blur, ChromaKey, ColorCorrection, ColorKey, CropPad, FitMode, LumaKey, Scroll,
    Sharpen,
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

/// Default multi-track audio routing mask (Tracks 1–6 enabled).
pub const ALL_AUDIO_TRACKS_MASK: u8 = 0b0011_1111;

/// One layer of a scene: a source, where it sits, its filter chain, and multi-track audio routing.
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    pub name: String,
    pub source: SourceSpec,
    pub transform: Transform,
    pub visible: bool,
    pub fit: FitMode,
    pub chroma_key: Option<ChromaKey>,
    pub color: Option<ColorCorrection>,
    pub crop_pad: Option<CropPad>,
    pub color_key: Option<ColorKey>,
    pub luma_key: Option<LumaKey>,
    pub sharpen: Option<Sharpen>,
    pub blur: Option<Blur>,
    pub scroll: Option<Scroll>,
    pub opacity: f32,
    pub blend_mode: BlendMode,
    pub flip_h: bool,
    pub flip_v: bool,
    /// Bitmask of recording audio tracks (bits 0..5 -> Tracks 1..6) this layer routes into.
    pub audio_tracks: u8,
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
            crop_pad: None,
            color_key: None,
            luma_key: None,
            sharpen: None,
            blur: None,
            scroll: None,
            opacity: 1.0,
            blend_mode: BlendMode::Normal,
            flip_h: false,
            flip_v: false,
            audio_tracks: ALL_AUDIO_TRACKS_MASK,
        }
    }

    pub fn validate(&self) -> R<()> {
        if self.transform.width == 0 || self.transform.height == 0 {
            return Err(format!("The layer '{}' has no extent", self.name));
        }
        if let Some(key) = &self.chroma_key {
            key.validate()?;
        }
        if let Some(color) = &self.color {
            color.validate()?;
        }
        if let Some(ck) = &self.color_key {
            ck.validate()?;
        }
        if let Some(lk) = &self.luma_key {
            lk.validate()?;
        }
        if let Some(sh) = &self.sharpen {
            sh.validate()?;
        }
        if let Some(bl) = &self.blur {
            bl.validate()?;
        }
        if let Some(sc) = &self.scroll {
            sc.validate()?;
        }
        if !(0.0..=1.0).contains(&self.opacity) {
            return Err(format!("The layer '{}' opacity must be between 0 and 1", self.name));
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
        let mut obj = json!({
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
        if let Some(map) = obj.as_object_mut() {
            if let Some(cp) = self.crop_pad {
                map.insert("crop_pad".into(), json!({"left": cp.left, "right": cp.right, "top": cp.top, "bottom": cp.bottom}));
            }
            if let Some(ck) = self.color_key {
                map.insert("color_key".into(), json!({"color": ck.color, "similarity": ck.similarity, "smoothness": ck.smoothness}));
            }
            if let Some(lk) = self.luma_key {
                map.insert("luma_key".into(), json!({"luma_min": lk.luma_min, "luma_max": lk.luma_max, "smooth_min": lk.smooth_min, "smooth_max": lk.smooth_max}));
            }
            if let Some(sh) = self.sharpen {
                map.insert("sharpen".into(), json!({"strength": sh.strength}));
            }
            if let Some(bl) = self.blur {
                map.insert("blur".into(), json!({"radius": bl.radius}));
            }
            if let Some(sc) = self.scroll {
                map.insert("scroll".into(), json!({"speed_x": sc.speed_x, "speed_y": sc.speed_y}));
            }
            if (self.opacity - 1.0).abs() > 1e-6 {
                map.insert("opacity".into(), json!(self.opacity));
            }
            if self.blend_mode != BlendMode::Normal {
                map.insert("blend_mode".into(), json!(self.blend_mode.name()));
            }
            if self.flip_h {
                map.insert("flip_h".into(), json!(true));
            }
            if self.flip_v {
                map.insert("flip_v".into(), json!(true));
            }
            if self.audio_tracks != ALL_AUDIO_TRACKS_MASK {
                map.insert("audio_tracks".into(), json!(self.audio_tracks));
            }
        }
        obj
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
        let crop_pad = match value.get("crop_pad") {
            Some(Value::Null) | None => None,
            Some(v) => Some(CropPad {
                left: v.get("left").and_then(Value::as_u64).unwrap_or(0) as u32,
                right: v.get("right").and_then(Value::as_u64).unwrap_or(0) as u32,
                top: v.get("top").and_then(Value::as_u64).unwrap_or(0) as u32,
                bottom: v.get("bottom").and_then(Value::as_u64).unwrap_or(0) as u32,
            }),
        };
        let color_key = match value.get("color_key") {
            Some(Value::Null) | None => None,
            Some(v) => {
                let mut col = [0u8, 255, 0, 255];
                if let Some(arr) = v.get("color").and_then(Value::as_array) {
                    if arr.len() == 4 {
                        for (slot, ch) in col.iter_mut().zip(arr.iter()) {
                            *slot = ch.as_u64().unwrap_or(0) as u8;
                        }
                    }
                }
                Some(ColorKey {
                    color: col,
                    similarity: v.get("similarity").and_then(Value::as_f64).unwrap_or(0.15) as f32,
                    smoothness: v.get("smoothness").and_then(Value::as_f64).unwrap_or(0.08) as f32,
                })
            }
        };
        let luma_key = match value.get("luma_key") {
            Some(Value::Null) | None => None,
            Some(v) => Some(LumaKey {
                luma_min: v.get("luma_min").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                luma_max: v.get("luma_max").and_then(Value::as_f64).unwrap_or(1.0) as f32,
                smooth_min: v.get("smooth_min").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                smooth_max: v.get("smooth_max").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            }),
        };
        let sharpen = match value.get("sharpen") {
            Some(Value::Null) | None => None,
            Some(v) => Some(Sharpen {
                strength: v.get("strength").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            }),
        };
        let blur = match value.get("blur") {
            Some(Value::Null) | None => None,
            Some(v) => Some(Blur {
                radius: v.get("radius").and_then(Value::as_u64).unwrap_or(0) as u32,
            }),
        };
        let scroll = match value.get("scroll") {
            Some(Value::Null) | None => None,
            Some(v) => Some(Scroll {
                speed_x: v.get("speed_x").and_then(Value::as_f64).unwrap_or(0.0) as f32,
                speed_y: v.get("speed_y").and_then(Value::as_f64).unwrap_or(0.0) as f32,
            }),
        };
        let opacity = value.get("opacity").and_then(Value::as_f64).unwrap_or(1.0) as f32;
        let blend_mode = match value.get("blend_mode").and_then(Value::as_str) {
            Some(b) => BlendMode::parse(b)
                .ok_or_else(|| format!("The layer '{name}' names an unknown blend mode: {b}"))?,
            None => BlendMode::Normal,
        };
        let flip_h = value.get("flip_h").and_then(Value::as_bool).unwrap_or(false);
        let flip_v = value.get("flip_v").and_then(Value::as_bool).unwrap_or(false);
        let audio_tracks = value
            .get("audio_tracks")
            .and_then(Value::as_u64)
            .map(|v| (v as u8) & ALL_AUDIO_TRACKS_MASK)
            .unwrap_or(ALL_AUDIO_TRACKS_MASK);
        let layer = Self {
            name,
            source: SourceSpec { kind, id },
            transform,
            visible,
            fit,
            chroma_key,
            color,
            crop_pad,
            color_key,
            luma_key,
            sharpen,
            blur,
            scroll,
            opacity,
            blend_mode,
            flip_h,
            flip_v,
            audio_tracks,
        };
        layer.validate()?;
        Ok(layer)
    }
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
