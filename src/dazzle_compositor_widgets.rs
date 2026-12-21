//! The compositor widget and the binding that carries it: the declaration,
//! the surface that reads it and the commands the product dispatches from
//! it.
//!
//! The surface holds the plan the controls describe and hands it to the
//! compositor engine, so the picture the panel writes is the picture the
//! command line writes from the same plan. The surface reads its controls
//! from the declaration it carries, so a control the declaration does not
//! name is never dispatched.

use std::sync::OnceLock;

use serde_json::{json, Value};

use crate::compositor;
use crate::design_widgets::{self, Declaration};
use crate::disc::R;

const COMPOSITOR_SOURCE: &str =
    include_str!("../design/widgets/widget.disc-library.compositor.dzv3");

/// The declaration id of the compositor widget.
pub const COMPOSITOR_ID: &str = "widget.disc-library.compositor";

/// The object tree node that carries the layers of the plan.
pub const LAYERS_NODE_ID: &str = "widget.disc-library.compositor.content.layers";
/// The object tree node that carries the key controls.
pub const KEY_GROUP_ID: &str = "widget.disc-library.compositor.content.key";
/// The object tree node that carries the layout controls.
pub const LAYOUT_GROUP_ID: &str = "widget.disc-library.compositor.content.layout";
/// The object tree node that carries the change controls.
pub const CHANGE_GROUP_ID: &str = "widget.disc-library.compositor.content.change";
/// The object tree node that carries the output control.
pub const OUTPUT_GROUP_ID: &str = "widget.disc-library.compositor.content.output";

/// The kinds of key the compositor panel offers.
pub const KEY_MODES: [&str; 3] = ["none", "chroma", "luma"];
/// The layouts the compositor panel offers.
pub const LAYOUTS: [&str; 4] = ["custom", "side_by_side", "top_bottom", "grid_2x2"];
/// The changes between two pictures the compositor panel offers.
pub const TRANSITIONS: [&str; 7] = [
    "cross_dissolve",
    "dip_to_black",
    "dip_to_white",
    "wipe",
    "slide",
    "push",
    "iris",
];
/// The directions a change travels in.
pub const DIRECTIONS: [&str; 4] = ["left", "right", "up", "down"];

/// The compositor declaration.
///
/// Panics when the declaration cannot be read, which is an authoring error
/// the tests catch rather than a state the running surface can reach.
pub fn compositor_declaration() -> &'static Declaration {
    static DECLARATION: OnceLock<Declaration> = OnceLock::new();
    DECLARATION.get_or_init(|| {
        design_widgets::parse(
            COMPOSITOR_SOURCE,
            &design_widgets::WIDGET,
            design_widgets::WIDGET_CATALOG,
            "widget",
        )
        .unwrap_or_else(|error| panic!("the compositor declaration is unreadable: {error}"))
    })
}

/// Collect every command a declaration carries, as the node that declares it
/// and the command name, in a stable order.
pub fn declared_commands(declaration: &Declaration) -> Vec<(String, String)> {
    let mut out: Vec<(String, String)> = declaration
        .nodes
        .iter()
        .filter_map(|node| {
            node.text("command")
                .map(|command| (node.id.clone(), command.to_owned()))
        })
        .collect();
    out.sort();
    out
}

/// One layer of the plan the panel holds.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerRow {
    /// The name the plan knows the layer by.
    pub id: String,
    /// The file the layer plays.
    pub source: String,
}

/// The compositor widget surface bound to the compositor engine.
///
/// It holds the layers of the plan, the key, the layout, the change and the
/// file the picture is written to, and it draws the picture with the
/// compositor engine itself.
pub struct CompositorSurface {
    declaration: &'static Declaration,
    layers: Vec<LayerRow>,
    background: String,
    key_mode: String,
    key_colour: String,
    similarity: f32,
    smoothness: f32,
    spill: f32,
    layout: String,
    border_width: f32,
    shadow_opacity: f32,
    transition: String,
    direction: String,
    duration_ms: u32,
    easing: String,
    first: String,
    second: String,
    output: String,
    width: u32,
    height: u32,
    fps: u32,
    report: Option<Value>,
}

impl CompositorSurface {
    /// A surface over an empty plan.
    pub fn new() -> Self {
        Self {
            declaration: compositor_declaration(),
            layers: Vec::new(),
            background: String::new(),
            key_mode: "chroma".to_string(),
            key_colour: "green".to_string(),
            similarity: 0.3,
            smoothness: 0.1,
            spill: 0.0,
            layout: "custom".to_string(),
            border_width: 0.0,
            shadow_opacity: 0.0,
            transition: "cross_dissolve".to_string(),
            direction: "right".to_string(),
            duration_ms: 900,
            easing: "linear".to_string(),
            first: String::new(),
            second: String::new(),
            output: String::new(),
            width: 640,
            height: 360,
            fps: 25,
            report: None,
        }
    }

    /// The declaration the surface reads its controls from.
    pub fn declaration(&self) -> &'static Declaration {
        self.declaration
    }

    /// The layers the plan holds.
    pub fn layers(&self) -> &[LayerRow] {
        &self.layers
    }

    /// Add a layer that plays the given file.
    pub fn add_layer(&mut self, id: &str, source: &str) {
        self.layers.push(LayerRow {
            id: id.to_owned(),
            source: source.to_owned(),
        });
    }

    /// Remove a layer by index.
    pub fn remove_layer(&mut self, index: usize) {
        if index < self.layers.len() {
            self.layers.remove(index);
        }
    }

    /// Reorder two adjacent layers in the stack.
    pub fn swap_layers(&mut self, a: usize, b: usize) {
        if a < self.layers.len() && b < self.layers.len() {
            self.layers.swap(a, b);
        }
    }

    /// The file the background of the plan plays.
    pub fn set_background(&mut self, path: &str) {
        self.background = path.to_owned();
    }

    /// The file the first picture of a change plays.
    pub fn set_first(&mut self, path: &str) {
        self.first = path.to_owned();
    }

    /// The file the second picture of a change plays.
    pub fn set_second(&mut self, path: &str) {
        self.second = path.to_owned();
    }

    /// The file the picture is written to.
    pub fn set_output_path(&mut self, path: &str) {
        self.output = path.to_owned();
    }

    /// The size of the canvas the panel draws on.
    pub fn set_canvas(&mut self, width: u32, height: u32, fps: u32) {
        self.width = width.max(16);
        self.height = height.max(16);
        self.fps = fps.max(1);
    }

    /// Update only the frame rate of the canvas.
    pub fn set_fps(&mut self, fps: u32) {
        self.fps = fps.max(1);
    }

    pub fn background(&self) -> &str {
        &self.background
    }
    pub fn first(&self) -> &str {
        &self.first
    }
    pub fn second(&self) -> &str {
        &self.second
    }
    pub fn output(&self) -> &str {
        &self.output
    }
    pub fn canvas(&self) -> (u32, u32, u32) {
        (self.width, self.height, self.fps)
    }
    pub fn key_mode(&self) -> &str {
        &self.key_mode
    }
    pub fn key_colour(&self) -> &str {
        &self.key_colour
    }
    pub fn similarity(&self) -> f32 {
        self.similarity
    }
    pub fn smoothness(&self) -> f32 {
        self.smoothness
    }
    pub fn spill(&self) -> f32 {
        self.spill
    }
    pub fn layout(&self) -> &str {
        &self.layout
    }
    pub fn border_width(&self) -> f32 {
        self.border_width
    }
    pub fn shadow_opacity(&self) -> f32 {
        self.shadow_opacity
    }
    pub fn transition(&self) -> &str {
        &self.transition
    }
    pub fn direction(&self) -> &str {
        &self.direction
    }
    pub fn duration_ms(&self) -> u32 {
        self.duration_ms
    }
    pub fn easing(&self) -> &str {
        &self.easing
    }

    /// Store the report of an asynchronous render run.
    pub fn set_report(&mut self, report: Value) {
        self.report = Some(report);
    }

    /// Choose the kind of key the layers carry.
    pub fn select_key_mode(&mut self, mode: &str) -> R<()> {
        if !KEY_MODES.contains(&mode) {
            return Err(format!("There is no key called {mode}"));
        }
        self.key_mode = mode.to_owned();
        Ok(())
    }

    /// Name the colour the key takes out.
    pub fn set_key_colour(&mut self, colour: &str) -> R<()> {
        let trimmed = colour.trim();
        if trimmed.is_empty() {
            return Err("The key names no colour".to_string());
        }
        if compositor::named_colour(trimmed).is_none() {
            return Err(format!("Unknown key colour '{trimmed}'"));
        }
        self.key_colour = trimmed.to_owned();
        Ok(())
    }

    /// Choose the layout the layers are drawn in.
    pub fn select_layout(&mut self, layout: &str) -> R<()> {
        if !LAYOUTS.contains(&layout) {
            return Err(format!("There is no layout called {layout}"));
        }
        self.layout = layout.to_owned();
        Ok(())
    }

    /// Choose the change between the two pictures.
    pub fn select_transition(&mut self, transition: &str) -> R<()> {
        if !TRANSITIONS.contains(&transition) {
            return Err(format!("There is no change called {transition}"));
        }
        self.transition = transition.to_owned();
        Ok(())
    }

    /// Choose the side the change travels towards.
    pub fn select_direction(&mut self, direction: &str) -> R<()> {
        if !DIRECTIONS.contains(&direction) {
            return Err(format!("There is no direction called {direction}"));
        }
        self.direction = direction.to_owned();
        Ok(())
    }

    /// Choose the way the change speeds up and slows down.
    pub fn select_easing(&mut self, easing: &str) -> R<()> {
        if crate::studio_compositor::Easing::parse(easing).is_none() {
            return Err(format!("There is no easing called {easing}"));
        }
        self.easing = easing.to_owned();
        Ok(())
    }

    /// Set the value a stepper of the declaration carries.
    pub fn set_field(&mut self, field: &str, value: f64) -> R<()> {
        if !value.is_finite() {
            return Err(format!("Field '{field}' must be finite"));
        }
        match field {
            "key_similarity" => self.similarity = (value as f32).clamp(0.0, 1.0),
            "key_smoothness" => self.smoothness = (value as f32).clamp(0.0, 1.0),
            "key_spill" => self.spill = (value as f32).clamp(0.0, 1.0),
            "border_width" => self.border_width = (value as f32).max(0.0),
            "shadow_opacity" => self.shadow_opacity = (value as f32).clamp(0.0, 1.0),
            "transition_duration" => self.duration_ms = value.max(1.0) as u32,
            other => return Err(format!("The compositor panel carries no field {other}")),
        }
        Ok(())
    }

    /// The report of the last draw, when a draw has finished.
    pub fn report(&self) -> Option<&Value> {
        self.report.as_ref()
    }

    /// The key the layers carry, as the engine reads it.
    fn key(&self) -> Option<Value> {
        match self.key_mode.as_str() {
            "none" => None,
            "chroma" => Some(json!({
                "type": "chroma",
                "color": self.key_colour,
                "similarity": self.similarity,
                "smoothness": self.smoothness,
                "spill": self.spill,
            })),
            _ => Some(json!({
                "type": "luma",
                "threshold": self.similarity,
                "softness": self.smoothness,
                "range": "bright",
            })),
        }
    }

    /// The border and the shadow a layer carries.
    fn finish(&self) -> (Option<Value>, Option<Value>) {
        let border = (self.border_width > 0.0).then(|| {
            json!({"width": self.border_width, "color": [255, 255, 255]})
        });
        let shadow = (self.shadow_opacity > 0.0).then(|| {
            json!({
                "offset_x": 4,
                "offset_y": 4,
                "blur": 1,
                "opacity": self.shadow_opacity,
                "color": [0, 0, 0],
            })
        });
        (border, shadow)
    }

    /// The request that previews the whole plan without requiring an output path.
    pub fn preview_plan_request(&self) -> R<Value> {
        if self.layers.is_empty() {
            return Err("The plan holds no layer".to_string());
        }
        let (border, shadow) = self.finish();
        let key = self.key();
        let layers = self
            .layers
            .iter()
            .map(|layer| {
                let mut entry = json!({
                    "id": layer.id,
                    "source": layer.source,
                    "position": [0, 0],
                    "scale": [1, 1],
                });
                if let Some(key) = &key {
                    entry["key"] = key.clone();
                }
                if let Some(border) = &border {
                    entry["border"] = border.clone();
                }
                if let Some(shadow) = &shadow {
                    entry["shadow"] = shadow.clone();
                }
                entry
            })
            .collect::<Vec<Value>>();
        let mut request = json!({
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "layout": self.layout,
            "layers": layers,
        });
        if !self.background.is_empty() {
            request["background"] = Value::String(self.background.clone());
        }
        Ok(request)
    }

    /// The request that draws the whole plan.
    pub fn plan_request(&self) -> R<Value> {
        if self.output.is_empty() {
            return Err("The plan names no output".to_string());
        }
        let mut request = self.preview_plan_request()?;
        request["output"] = Value::String(self.output.clone());
        Ok(request)
    }

    /// The request that previews a transition without requiring an output path.
    pub fn preview_change_request(&self) -> R<Value> {
        if self.first.is_empty() || self.second.is_empty() {
            return Err("The change names no picture to come from or go to".to_string());
        }
        Ok(json!({
            "first": self.first,
            "second": self.second,
            "width": self.width,
            "height": self.height,
            "fps": self.fps,
            "transition.kind": self.transition,
            "transition.direction": self.direction,
            "transition.duration_ms": self.duration_ms,
            "transition.easing": self.easing,
        }))
    }

    /// The request that draws the change between the two pictures.
    pub fn change_request(&self) -> R<Value> {
        if self.output.is_empty() {
            return Err("The change names no output".to_string());
        }
        let mut request = self.preview_change_request()?;
        request["output"] = Value::String(self.output.clone());
        Ok(request)
    }

    /// Draw the whole plan and keep the report.
    pub fn render(&mut self) -> R<Value> {
        let request = self.plan_request()?;
        let report = compositor::operation("composite", &request)?;
        self.report = Some(report.clone());
        Ok(report)
    }

    /// Draw the change between the two pictures and keep the report.
    pub fn apply_change(&mut self) -> R<Value> {
        let request = self.change_request()?;
        let report = compositor::operation("transition", &request)?;
        self.report = Some(report.clone());
        Ok(report)
    }

    /// Draw the layers in the chosen layout and keep the report.
    pub fn apply_layout(&mut self) -> R<Value> {
        let request = self.plan_request()?;
        let report = compositor::operation("composite", &request)?;
        self.report = Some(report.clone());
        Ok(report)
    }

    /// Take the chosen colour out of the first layer and keep the report.
    pub fn apply_key(&mut self) -> R<Value> {
        let request = self.plan_request()?;
        let report = compositor::operation("composite", &request)?;
        self.report = Some(report.clone());
        Ok(report)
    }

    /// The values the status surface of the widget shows.
    pub fn readouts(&self) -> Vec<(String, String)> {
        let declaration = self.declaration;
        let rows = |group: &str| -> Vec<(String, String)> {
            let Some(index) = declaration.nodes.iter().position(|node| node.id == group) else {
                return Vec::new();
            };
            declaration
                .children(index)
                .iter()
                .filter_map(|node| {
                    let field = node.text("field")?;
                    Some((field.to_owned(), self.value_of(field)))
                })
                .collect()
        };
        let mut out = Vec::new();
        for (field, value) in rows(KEY_GROUP_ID) {
            out.push((field, value));
        }
        for (field, value) in rows(LAYOUT_GROUP_ID) {
            out.push((field, value));
        }
        for (field, value) in rows(CHANGE_GROUP_ID) {
            out.push((field, value));
        }
        out.push(("layers".to_string(), self.layers.len().to_string()));
        out.push(("output".to_string(), self.output.clone()));
        out
    }

    /// The value one field of the plan holds, in the words the widget shows.
    fn value_of(&self, field: &str) -> String {
        match field {
            "key_similarity" => format!("{:.0}", self.similarity * 100.0),
            "key_smoothness" => format!("{:.0}", self.smoothness * 100.0),
            "key_spill" => format!("{:.0}", self.spill * 100.0),
            "border_width" => format!("{:.0}", self.border_width),
            "shadow_opacity" => format!("{:.0}", self.shadow_opacity * 100.0),
            "transition_duration" => self.duration_ms.to_string(),
            _ => String::new(),
        }
    }

    /// Dispatch one command the widget declares.
    pub fn run(&mut self, command: &str, args: Option<&str>) -> R<Option<String>> {
        let arguments = match args {
            None => Value::Null,
            Some(text) => serde_json::from_str::<Value>(text)
                .map_err(|error| format!("Invalid arguments for '{command}': {error}"))?,
        };
        let check_keys = |allowed: &[&str]| -> R<()> {
            if arguments.is_null() {
                return Ok(());
            }
            let Some(map) = arguments.as_object() else {
                return Err(format!("Arguments for '{command}' must be a JSON object"));
            };
            for key in map.keys() {
                if !allowed.contains(&key.as_str()) {
                    return Err(format!("Unknown argument '{key}' for command '{command}'"));
                }
            }
            Ok(())
        };
        let text = |name: &str| -> String {
            arguments
                .get(name)
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_owned()
        };
        match command {
            "select_key_mode" => {
                check_keys(&["mode"])?;
                self.select_key_mode(&text("mode")).map(|_| None)
            }
            "set_key_colour" => {
                check_keys(&["colour", "color"])?;
                let c = arguments
                    .get("colour")
                    .or_else(|| arguments.get("color"))
                    .and_then(Value::as_str)
                    .unwrap_or_default();
                self.set_key_colour(c).map(|_| None)
            }
            "select_layout" => {
                check_keys(&["layout"])?;
                self.select_layout(&text("layout")).map(|_| None)
            }
            "select_transition" => {
                check_keys(&["transition"])?;
                self.select_transition(&text("transition")).map(|_| None)
            }
            "select_direction" => {
                check_keys(&["direction"])?;
                self.select_direction(&text("direction")).map(|_| None)
            }
            "select_easing" => {
                check_keys(&["easing"])?;
                self.select_easing(&text("easing")).map(|_| None)
            }
            "set_output_path" => {
                check_keys(&["path"])?;
                self.set_output_path(&text("path"));
                Ok(None)
            }
            "set_field" => {
                check_keys(&["field", "value"])?;
                let field = text("field");
                let value = arguments
                    .get("value")
                    .and_then(Value::as_f64)
                    .ok_or_else(|| "Command 'set_field' requires a numeric 'value'".to_string())?;
                self.set_field(&field, value).map(|_| None)
            }
            "apply_key" => {
                check_keys(&[])?;
                self.apply_key().map(|report| Some(report.to_string()))
            }
            "apply_layout" => {
                check_keys(&[])?;
                self.apply_layout().map(|report| Some(report.to_string()))
            }
            "apply_change" => {
                check_keys(&[])?;
                self.apply_change().map(|report| Some(report.to_string()))
            }
            "render" => {
                check_keys(&[])?;
                self.render().map(|report| Some(report.to_string()))
            }
            other => Err(format!("The compositor panel does not dispatch {other}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::media_pipeline::color;
    use crate::media_pipeline::compute::ComputeTopology;
    use crate::media_pipeline::h264::RealH264Encoder;
    use crate::media_pipeline::mp4::Mp4Writer;
    use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicU32, Ordering};

    /// The side of the pictures the tests write.
    const SIDE: u32 = 64;

    /// The counter that keeps the scratch folders apart.
    static SCRATCH_SEQ: AtomicU32 = AtomicU32::new(0);

    /// A fresh folder for a test, emptied before the test uses it.
    fn scratch(label: &str) -> PathBuf {
        let seq = SCRATCH_SEQ.fetch_add(1, Ordering::SeqCst);
        let path = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("bloat")
            .join("scratch")
            .join("compositor-widget")
            .join(format!("{label}-{}-{seq}", std::process::id()));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("the scratch folder is created");
        path
    }

    /// Write a clip of one colour with the encoder of the program.
    fn write_clip(path: &Path, frames: u32, colour: [u8; 3]) {
        let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
        let mut encoder = RealH264Encoder::new(SIDE as usize, SIDE as usize, 10, 4_000);
        let mut writer =
            Mp4Writer::create(path, SIDE, SIDE, 10, &MediaTags::default(), &[]).expect("the file");
        writer.set_video_config(encoder.avcc_record());
        for index in 0..frames {
            let mut rgb = Vec::with_capacity((SIDE * SIDE * 3) as usize);
            for _ in 0..SIDE * SIDE {
                rgb.extend_from_slice(&colour);
            }
            let (y, u, v) =
                color::rgb24_to_yuv420p(&rgb, SIDE as usize, SIDE as usize).expect("the colour");
            let pts_us = u64::from(index) * 100_000;
            let keyframe = index % 15 == 0;
            let (frame, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
            writer
                .write_video_sample(&frame.avcc_sample, frame.keyframe)
                .expect("the picture");
        }
        writer.finish().expect("the file is finished");
    }

    #[test]
    fn the_declaration_is_read_and_conforms_to_the_catalog() {
        let declaration = compositor_declaration();
        assert_eq!(declaration.id, COMPOSITOR_ID);
        assert!(declaration.nodes.iter().any(|node| node.id == LAYERS_NODE_ID));
        assert!(declaration.nodes.iter().any(|node| node.id == OUTPUT_GROUP_ID));
        // Clean upstreamable .dzv3: zero host paths and zero stale telemetry contracts.
        for forbidden in ["/home/", "/Users/", "C:\\", "/mnt/", "disc_condition", "retry_histogram"]
        {
            assert!(
                !COMPOSITOR_SOURCE.contains(forbidden),
                "compositor.dzv3 must not contain '{forbidden}'"
            );
        }
    }

    #[test]
    fn the_widget_declares_the_commands_the_surface_dispatches() {
        let declaration = compositor_declaration();
        let commands = declared_commands(declaration);
        for command in [
            "select_key_mode",
            "set_key_colour",
            "select_layout",
            "select_transition",
            "select_direction",
            "select_easing",
            "set_output_path",
            "set_field",
            "apply_key",
            "apply_layout",
            "apply_change",
            "render",
        ] {
            assert!(
                commands.iter().any(|(_, name)| name == command),
                "the widget declares no command {command}"
            );
        }
    }

    #[test]
    fn a_command_the_widget_does_not_declare_is_refused() {
        let mut surface = CompositorSurface::new();
        let error = surface
            .run("export_plan", None)
            .expect_err("the panel refuses a command it does not declare");
        assert!(error.contains("export_plan"));
    }

    #[test]
    fn the_panel_draws_the_plan_it_holds() {
        let folder = scratch("plan");
        let subject = folder.join("subject.mp4");
        write_clip(&subject, 6, [0, 255, 0]);
        let output = folder.join("plan.mp4");
        let mut surface = CompositorSurface::new();
        surface.add_layer("subject", &subject.to_string_lossy());
        surface.set_output_path(&output.to_string_lossy());
        surface.set_key_colour("green").expect("the colour is named");
        surface.select_key_mode("chroma").expect("the key is chosen");
        let report = surface.render().expect("the plan is drawn");
        assert_eq!(report["frames"], 6);
        assert!(output.exists(), "the file is written");
        let tracks = crate::media_pipeline::mp4::read_tracks(&output).expect("the file holds tracks");
        assert!(tracks.iter().any(|track| track.is_video()));
    }

    #[test]
    fn the_panel_draws_the_change_between_two_pictures() {
        let folder = scratch("change");
        let first = folder.join("first.mp4");
        let second = folder.join("second.mp4");
        write_clip(&first, 8, [200, 40, 40]);
        write_clip(&second, 8, [40, 40, 200]);
        let output = folder.join("change.mp4");
        let mut surface = CompositorSurface::new();
        surface.set_first(&first.to_string_lossy());
        surface.set_second(&second.to_string_lossy());
        surface.set_output_path(&output.to_string_lossy());
        surface
            .select_transition("wipe")
            .expect("the change is chosen");
        surface
            .select_direction("right")
            .expect("the direction is chosen");
        let report = surface.apply_change().expect("the change is drawn");
        assert!(report["frames"].as_u64().unwrap_or(0) > 0);
        assert!(output.exists(), "the file is written");
    }

    #[test]
    fn the_panel_refuses_a_key_the_engine_does_not_carry() {
        let mut surface = CompositorSurface::new();
        let error = surface
            .select_key_mode("blur")
            .expect_err("the panel refuses a key it does not offer");
        assert!(error.contains("blur"));
    }

    #[test]
    fn the_panel_shows_the_values_the_status_carries() {
        let mut surface = CompositorSurface::new();
        surface.select_layout("grid_2x2").expect("the layout is chosen");
        surface.set_field("key_similarity", 0.5).expect("the field is set");
        let readouts = surface.readouts();
        assert!(readouts
            .iter()
            .any(|(field, value)| field == "key_similarity" && value == "50"));
        assert!(readouts.iter().any(|(field, _)| field == "layers"));
        assert!(readouts.iter().any(|(field, _)| field == "output"));
    }
}
