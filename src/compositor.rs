//! The compositor: keying, mattes, layered layouts and frame-rendered
//! transitions over real media files.
//!
//! The engine here is the one the command line, the JSON-RPC bridge, the
//! render queue and the compositor panel all call, so every path produces
//! the same picture from the same plan. Every picture it draws comes from a
//! decoded frame of a real file and every picture it writes is encoded into
//! a real MP4.

use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::keying::{self, ChromaKeySettings, KeyDistance, LumaKeyRange, LumaKeySettings};
use crate::media_pipeline::color;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::h264::{BaselineH264Decoder, RealH264Encoder};
use crate::media_pipeline::mp4::{self, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::scene_transitions;
use crate::studio_compositor::{
    apply_transform, blend_pixel, resize_pixels, BlendMode, Easing, Frame, PixelFormat, Rect, Rgb,
    Transform, Vec2,
};

type R<T> = Result<T, String>;

/// The names the compositor answers to.
pub const OPERATIONS: &[&'static str] = &[
    "chroma_key",
    "composite",
    "transition",
    "compositor_describe",
    "compositor_widgets",
];

/// The dotted names the compositor answers to as well.
///
/// The dotted names say what the operation does, so a caller that lists the
/// tools of the program can ask for the one it means by name.
pub const ALIASES: &[(&'static str, &'static str)] = &[
    ("chroma_key.apply", "chroma_key"),
    ("matte.composite", "composite"),
    ("compositor.render", "composite"),
    ("transition.render", "transition"),
    ("compositor.describe", "compositor_describe"),
    ("compositor.panel", "compositor_widgets"),
];

/// The operation a name stands for, if it names one.
pub fn operation_name(name: &str) -> Option<&'static str> {
    if let Some(operation) = OPERATIONS.iter().find(|operation| **operation == name) {
        return Some(operation);
    }
    ALIASES
        .iter()
        .find(|(alias, _)| *alias == name)
        .map(|(_, operation)| *operation)
}

/// How a layer's pixels are keyed.
#[derive(Clone, Debug, PartialEq)]
pub enum KeySpec {
    /// A colour is keyed out.
    Chroma(ChromaKeySettings),
    /// A brightness range is keyed out.
    Luma(LumaKeySettings),
}

/// The matte that decides which parts of a layer are shown.
#[derive(Clone, Debug, PartialEq)]
pub struct MatteSpec {
    /// The name of the layer in the same plan the matte comes from.
    pub layer: Option<String>,
    /// The file the matte comes from, when it comes from its own clip.
    pub source: Option<String>,
    /// The matte is turned upside down.
    pub inverted: bool,
    /// The matte layer carries premultiplied alpha.
    pub premultiplied: bool,
    /// The brightness of the matte is used instead of its alpha.
    pub use_luma: bool,
}

/// The border drawn around a layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BorderSpec {
    /// The width of the border, in pixels.
    pub width: f32,
    /// The colour of the border.
    pub color: [u8; 3],
}

/// The shadow a layer casts on what lies below it.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowSpec {
    /// How far the shadow is moved to the right, in pixels.
    pub offset_x: f32,
    /// How far the shadow is moved down, in pixels.
    pub offset_y: f32,
    /// The width of the soft edge of the shadow, in pixels.
    pub blur: f32,
    /// The strength of the shadow, from 0 to 1.
    pub opacity: f32,
    /// The colour of the shadow.
    pub color: [u8; 3],
}

/// One layer of the stack.
#[derive(Clone, Debug, PartialEq)]
pub struct LayerSpec {
    /// The name the plan knows the layer by.
    pub id: String,
    /// The file the layer plays.
    pub source: String,
    /// The place of the top left corner of the layer on the canvas, in pixels.
    pub position: [f32; 2],
    /// The size of the layer relative to the size of its own file.
    pub scale: [f32; 2],
    /// The turn of the layer about its centre, in degrees.
    pub rotation: f32,
    /// The part of the source that is shown, as a share of the source.
    pub crop: Option<[f32; 4]>,
    /// The share of the layer that is drawn, from 0 to 1.
    pub opacity: f32,
    /// How the layer is laid over the layers below it.
    pub blend: BlendMode,
    /// The key the layer is keyed with.
    pub key: Option<KeySpec>,
    /// The matte the layer is shown through.
    pub matte: Option<MatteSpec>,
    /// The border drawn around the layer.
    pub border: Option<BorderSpec>,
    /// The shadow the layer casts.
    pub shadow: Option<ShadowSpec>,
    /// The layer is drawn.
    pub visible: bool,
}

impl Default for LayerSpec {
    fn default() -> Self {
        Self {
            id: String::new(),
            source: String::new(),
            position: [0.0, 0.0],
            scale: [1.0, 1.0],
            rotation: 0.0,
            crop: None,
            opacity: 1.0,
            blend: BlendMode::Normal,
            key: None,
            matte: None,
            border: None,
            shadow: None,
            visible: true,
        }
    }
}

/// The way a stack of layers is laid out.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Layout {
    /// Every layer sits where the plan puts it.
    #[default]
    Custom,
    /// The layers sit in a row.
    SideBySide,
    /// The layers sit in a column.
    TopBottom,
    /// The layers sit in four quarters.
    Grid2x2,
}

/// The change of picture between two clips.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransitionKind {
    /// The two pictures are mixed into each other.
    #[default]
    CrossDissolve,
    /// The picture fades to black and comes back.
    DipToBlack,
    /// The picture fades to white and comes back.
    DipToWhite,
    /// An edge crosses the canvas and the new picture comes in behind it.
    Wipe,
    /// The new picture slides over the old one.
    Slide,
    /// The new picture slides in and pushes the old one away.
    Push,
    /// A circle opens or closes over the picture.
    Iris,
}

/// The way a transition moves.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TransitionDirection {
    /// The edge travels to the right.
    #[default]
    Right,
    /// The edge travels to the left.
    Left,
    /// The edge travels down.
    Down,
    /// The edge travels up.
    Up,
}

impl TransitionDirection {
    /// The name the plan writes.
    pub fn name(self) -> &'static str {
        match self {
            TransitionDirection::Right => "right",
            TransitionDirection::Left => "left",
            TransitionDirection::Down => "down",
            TransitionDirection::Up => "up",
        }
    }

    /// The direction a stored name names, if it names one.
    pub fn parse(name: &str) -> Option<Self> {
        Some(match name {
            "right" => TransitionDirection::Right,
            "left" => TransitionDirection::Left,
            "down" => TransitionDirection::Down,
            "up" => TransitionDirection::Up,
            _ => return None,
        })
    }
}

/// The settings of a transition.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransitionSpec {
    /// The kind of change of picture.
    pub kind: TransitionKind,
    /// The way the change moves.
    pub direction: TransitionDirection,
    /// How long the change lasts, in milliseconds.
    pub duration_ms: u32,
    /// The pace the change moves at.
    pub easing: Easing,
    /// The width of the soft edge of a wipe, as a share of the frame.
    pub softness: f32,
    /// The circle of an iris opens rather than closes.
    pub iris_open: bool,
}

impl Default for TransitionSpec {
    fn default() -> Self {
        Self {
            kind: TransitionKind::CrossDissolve,
            direction: TransitionDirection::Right,
            duration_ms: 1000,
            easing: Easing::Linear,
            softness: 0.0,
            iris_open: true,
        }
    }
}

/// The values a plan falls back on when a layer names none of its own.
///
/// The values come from the settings the program holds, so the panel, the
/// command line and the bridge all start from the same numbers.
#[derive(Clone, Debug, PartialEq)]
pub struct Defaults {
    /// The colour that is keyed out.
    pub key_color: [u8; 3],
    /// The share of the colour range that is keyed out outright.
    pub similarity: f32,
    /// The width of the band the matte fades across.
    pub smoothness: f32,
    /// The share of the key colour taken out of the edges.
    pub spill: f32,
    /// The width of the soft edge of the matte, in pixels.
    pub feather: f32,
    /// How far the matte is pulled in from its edge, in pixels.
    pub choke: f32,
    /// How the distance from the key colour is measured.
    pub key_distance: KeyDistance,
    /// The brightness the luma key turns on.
    pub luma_threshold: f32,
    /// The width of the band the luma matte fades across.
    pub luma_softness: f32,
    /// Which end of the brightness range the luma key removes.
    pub luma_range: LumaKeyRange,
    /// The luma matte is turned upside down.
    pub luma_inverted: bool,
    /// The matte is turned upside down.
    pub matte_inverted: bool,
    /// The matte layer carries premultiplied alpha.
    pub matte_premultiplied: bool,
    /// The brightness of the matte is used instead of its alpha.
    pub matte_use_luma: bool,
    /// The share of a layer that is drawn.
    pub opacity: f32,
    /// The size of a layer relative to the size of its own file.
    pub scale: f32,
    /// The turn of a layer about its centre, in degrees.
    pub rotation: f32,
    /// The width of the border around a layer, in pixels.
    pub border_width: f32,
    /// How far the shadow of a layer is moved to the right, in pixels.
    pub shadow_offset_x: f32,
    /// How far the shadow of a layer is moved down, in pixels.
    pub shadow_offset_y: f32,
    /// The width of the soft edge of the shadow, in pixels.
    pub shadow_blur: f32,
    /// The strength of the shadow.
    pub shadow_opacity: f32,
    /// How a layer is laid over the layers below it.
    pub blend: BlendMode,
}

impl Default for Defaults {
    fn default() -> Self {
        Self {
            key_color: [0, 255, 0],
            similarity: 0.3,
            smoothness: 0.1,
            spill: 0.0,
            feather: 0.0,
            choke: 0.0,
            key_distance: KeyDistance::Chroma,
            luma_threshold: 0.1,
            luma_softness: 0.1,
            luma_range: LumaKeyRange::Dark,
            luma_inverted: false,
            matte_inverted: false,
            matte_premultiplied: false,
            matte_use_luma: false,
            opacity: 1.0,
            scale: 1.0,
            rotation: 0.0,
            border_width: 0.0,
            shadow_offset_x: 0.0,
            shadow_offset_y: 0.0,
            shadow_blur: 0.0,
            shadow_opacity: 0.0,
            blend: BlendMode::Normal,
        }
    }
}

/// The whole of a compositing job.
#[derive(Clone, Debug, PartialEq)]
pub struct CompositePlan {
    /// The width of the finished picture, in pixels.
    pub width: u32,
    /// The height of the finished picture, in pixels.
    pub height: u32,
    /// The rate the finished picture runs at.
    pub fps: u32,
    /// The colour the canvas starts as.
    pub background_color: [u8; 3],
    /// The file the canvas starts as, when it starts as a picture.
    pub background: Option<String>,
    /// The way the layers are laid out.
    pub layout: Layout,
    /// The layers, from the bottom of the stack upwards.
    pub layers: Vec<LayerSpec>,
}

impl Default for CompositePlan {
    fn default() -> Self {
        Self {
            width: 1280,
            height: 720,
            fps: 25,
            background_color: [0, 0, 0],
            background: None,
            layout: Layout::Custom,
            layers: Vec::new(),
        }
    }
}

/// What a finished job produced.
#[derive(Clone, Debug, PartialEq)]
pub struct RenderReport {
    /// The file that was written.
    pub output: PathBuf,
    /// The number of pictures in the file.
    pub frames: u32,
    /// The width of the finished picture.
    pub width: u32,
    /// The height of the finished picture.
    pub height: u32,
    /// The rate the finished picture runs at.
    pub fps: u32,
    /// The sound tracks the file carries, with the language of each.
    pub audio: Vec<AudioReport>,
}

/// What one sound track of a finished file carries.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioReport {
    /// The language of the track, as a three letter code.
    pub language: String,
    /// The name the track carries.
    pub name: String,
    /// The codec the track is coded in.
    pub codec: String,
}

/// Run one of the compositor operations.
pub fn operation(name: &str, request: &Value) -> R<Value> {
    match name {
        "chroma_key" => chroma_key(request),
        "composite" => composite(request),
        "transition" => transition(request),
        "compositor_describe" => Ok(describe()),
        "compositor_widgets" => widget(request),
        other => Err(format!("The compositor has no operation called {other}")),
    }
}

/// Run the commands the compositor panel declares.
///
/// The panel is the GUI face of the compositor: it holds the plan, its
/// controls change the plan and the draw commands write the file. A request
/// names the layers and the file the picture goes to, and the commands the
/// panel dispatches, in the order the GUI sends them.
pub fn widget(request: &Value) -> R<Value> {
    let mut surface = crate::dazzle_compositor_widgets::CompositorSurface::new();
    if let Some(Value::Array(layers)) = request.get("layers") {
        for layer in layers {
            let id = text(layer, "id").unwrap_or_else(|| "layer".to_string());
            let source = text(layer, "source")
                .ok_or_else(|| "The compositor panel names no source for a layer".to_string())?;
            surface.add_layer(&id, &source);
        }
    }
    if let Some(background) = text(request, "background") {
        surface.set_background(&background);
    }
    if let Some(first) = text(request, "first") {
        surface.set_first(&first);
    }
    if let Some(second) = text(request, "second") {
        surface.set_second(&second);
    }
    if let Some(output) = text(request, "output") {
        surface.set_output_path(&output);
    }
    if let (Some(width), Some(height)) = (
        request.get("width").and_then(Value::as_u64),
        request.get("height").and_then(Value::as_u64),
    ) {
        let fps = request.get("fps").and_then(Value::as_u64).unwrap_or(25);
        surface.set_canvas(width as u32, height as u32, fps as u32);
    }
    widget_settings(request, &mut surface)?;
    for (command, arguments) in widget_commands(request)? {
        surface.run(&command, arguments.as_deref())?;
    }
    let readouts = surface
        .readouts()
        .into_iter()
        .map(|(field, value)| json!({"field": field, "value": value}))
        .collect::<Vec<Value>>();
    let commands = crate::dazzle_compositor_widgets::declared_commands(surface.declaration())
        .into_iter()
        .map(|(node, command)| json!({"node": node, "command": command}))
        .collect::<Vec<Value>>();
    let layers = surface
        .layers()
        .iter()
        .map(|layer| json!({"id": layer.id, "source": layer.source}))
        .collect::<Vec<Value>>();
    Ok(json!({
        "widget": crate::dazzle_compositor_widgets::COMPOSITOR_ID,
        "groups": {
            "layers": crate::dazzle_compositor_widgets::LAYERS_NODE_ID,
            "key": crate::dazzle_compositor_widgets::KEY_GROUP_ID,
            "layout": crate::dazzle_compositor_widgets::LAYOUT_GROUP_ID,
            "change": crate::dazzle_compositor_widgets::CHANGE_GROUP_ID,
            "output": crate::dazzle_compositor_widgets::OUTPUT_GROUP_ID,
        },
        "layers": layers,
        "report": surface.report(),
        "readouts": readouts,
        "commands": commands,
    }))
}

/// The compositor settings a request carries, applied to the panel.
///
/// The settings the registry holds are the defaults the panel starts from,
/// and the commands the GUI sends change them afterwards.
fn widget_settings(request: &Value, surface: &mut crate::dazzle_compositor_widgets::CompositorSurface) -> R<()> {
    if let Some(colour) = text(request, "key.color") {
        surface.set_key_colour(&colour)?;
    }
    for (field, key) in [
        ("key_similarity", "key.similarity"),
        ("key_smoothness", "key.smoothness"),
        ("key_spill", "key.spill"),
        ("border_width", "layer.border_width"),
        ("shadow_opacity", "layer.shadow_opacity"),
        ("transition_duration", "transition.duration_ms"),
    ] {
        if let Some(value) = request.get(key).and_then(Value::as_f64) {
            surface.set_field(field, value)?;
        }
    }
    if let Some(layout) = text(request, "layout") {
        surface.select_layout(&layout)?;
    }
    if let Some(kind) = text(request, "transition.kind") {
        surface.select_transition(&kind)?;
    }
    if let Some(direction) = text(request, "transition.direction") {
        surface.select_direction(&direction)?;
    }
    if let Some(easing) = text(request, "transition.easing") {
        surface.select_easing(&easing)?;
    }
    Ok(())
}

/// The commands a request carries, in the order they are dispatched.
fn widget_commands(request: &Value) -> R<Vec<(String, Option<String>)>> {    let arguments_of = |value: &Value| -> Option<String> {
        value.get("arguments").map(|arguments| match arguments {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        })
    };
    let mut out = Vec::new();
    if let Some(Value::Array(items)) = request.get("commands") {
        for item in items {
            let command = text(item, "command")
                .ok_or_else(|| "The compositor panel names no command".to_string())?;
            out.push((command, arguments_of(item)));
        }
    }
    if out.is_empty() {
        if let Some(command) = text(request, "command") {
            out.push((command, arguments_of(request)));
        }
    }
    Ok(out)
}

/// Draw a whole plan into a file.
///
/// The render queue and the timeline call this, so a queued render writes
/// the same file the compositor operation writes.
pub fn render(plan: &CompositePlan, output: &Path) -> R<RenderReport> {
    render_plan(plan, output)
}

/// Read a whole plan out of a request and draw it into a file.
///
/// A request that names two clips is drawn as a change of picture; every
/// other request is drawn as a whole plan.
pub fn render_request(request: &Value, output: &Path) -> R<RenderReport> {
    if request.get("first").and_then(Value::as_str).is_some()
        && request.get("second").and_then(Value::as_str).is_some()
    {
        let first = text(request, "first").unwrap_or_default();
        let second = text(request, "second").unwrap_or_default();
        let spec = transition_from(request)?;
        return render_change(&first, &second, &spec, request, output);
    }
    let plan = plan_from(request)?;
    render(&plan, output)
}

/// Draw a transition between two clips into a file.
pub fn render_change(
    first: &str,
    second: &str,
    spec: &TransitionSpec,
    request: &Value,
    output: &Path,
) -> R<RenderReport> {
    render_transition(first, second, spec, request, output)
}

/// The description of every parameter the compositor holds.
pub fn describe() -> Value {
    json!({
        "operations": OPERATIONS,
        "fields": {
            "source": "the file the job plays",
            "background": "the file the canvas starts as",
            "background_color": "the colour the canvas starts as",
            "output": "the file the job writes",
            "width": "the width of the finished picture, in pixels",
            "height": "the height of the finished picture, in pixels",
            "fps": "the rate the finished picture runs at",
            "layers": "the layers of the stack, from the bottom of the stack upwards"
        },
        "key": {
            "type": "chroma or luma",
            "color": "the colour that is keyed out, as three numbers or as a name",
            "similarity": "the share of the colour range that is keyed out outright, from 0 to 1",
            "smoothness": "the width of the band the matte fades across, from 0 to 1",
            "spill": "the share of the key colour taken out of the edges, from 0 to 1",
            "feather": "the width of the soft edge of the matte, in pixels",
            "choke": "how far the matte is pulled in from its edge, in pixels",
            "distance": "how the distance from the key colour is measured, chroma or chebyshev"
        },
        "luma": {
            "threshold": "the brightness the key turns on, from 0 to 1",
            "softness": "the width of the band the matte fades across, from 0 to 1",
            "range": "which end of the brightness range is keyed out, dark or bright",
            "inverted": "the matte is turned upside down"
        },
        "matte": {
            "layer": "the name of the layer in the same plan the matte comes from",
            "source": "the file the matte comes from, when it comes from its own clip",
            "inverted": "the matte is turned upside down",
            "premultiplied": "the matte layer carries premultiplied alpha",
            "use_luma": "the brightness of the matte is used instead of its alpha"
        },
        "layer": {
            "id": "the name the plan knows the layer by",
            "source": "the file the layer plays",
            "position": "the place of the top left corner of the layer, in pixels",
            "scale": "the size of the layer relative to the size of its own file",
            "rotation": "the turn of the layer about its centre, in degrees",
            "crop": "the part of the source that is shown, as a share of the source",
            "opacity": "the share of the layer that is drawn, from 0 to 1",
            "blend": "how the layer is laid over the layers below it",
            "border": "the width of the border around the layer and its colour",
            "shadow": "the offset, blur, opacity and colour of the shadow the layer casts"
        },
        "layout": ["custom", "side_by_side", "top_bottom", "grid_2x2"],
        "transition": {
            "kind": ["cross_dissolve", "dip_to_black", "dip_to_white", "wipe", "slide", "push", "iris"],
            "direction": ["right", "left", "down", "up"],
            "duration_ms": "how long the change lasts, in milliseconds",
            "easing": Easing::Linear.name(),
            "softness": "the width of the soft edge of a wipe, as a share of the frame",
            "iris_open": "the circle of an iris opens rather than closes",
            "kinds_in_words": {
                "cross_dissolve": "the two pictures are mixed into each other",
                "dip_to_black": "the picture fades to black at the middle of the change and comes back",
                "dip_to_white": "the picture fades to white at the middle of the change and comes back",
                "wipe": "an edge crosses the canvas and the new picture comes in behind it",
                "slide": "the new picture slides in over the old one, which stays where it is",
                "push": "the new picture pushes the old one out at the far side of the travel",
                "iris": "a circle opens or closes over the picture"
            }
        },
        "blend_modes": [
            BlendMode::Normal.name(),
            BlendMode::Multiply.name(),
            BlendMode::Screen.name(),
            BlendMode::Overlay.name(),
            BlendMode::Add.name(),
            BlendMode::Lighten.name(),
            BlendMode::Darken.name(),
            BlendMode::Difference.name(),
        ],
    })
}

/// Key a clip against a colour and lay it over a background.
fn chroma_key(request: &Value) -> R<Value> {
    let source = text(request, "source")
        .ok_or_else(|| "The chroma key names no source".to_string())?;
    let output = text(request, "output")
        .ok_or_else(|| "The chroma key names no output".to_string())?;
    let defaults = defaults_from(request)?;
    let key = KeySpec::Chroma(ChromaKeySettings {
        color: defaults.key_color,
        similarity: defaults.similarity,
        smoothness: defaults.smoothness,
        spill: defaults.spill,
        feather: defaults.feather,
        choke: defaults.choke,
        distance: defaults.key_distance,
    });
    let mut layer = LayerSpec {
        id: "subject".to_string(),
        source,
        position: [0.0, 0.0],
        scale: [defaults.scale, defaults.scale],
        opacity: defaults.opacity,
        blend: defaults.blend,
        rotation: defaults.rotation,
        key: Some(key),
        ..LayerSpec::default()
    };
    if let Some(border) = request.get("border") {
        layer.border = Some(BorderSpec {
            width: number(border, "width", defaults.border_width) as f32,
            color: colour(border, "color", [255, 255, 255]),
        });
    }
    if let Some(shadow) = request.get("shadow") {
        layer.shadow = Some(ShadowSpec {
            offset_x: number(shadow, "offset_x", defaults.shadow_offset_x) as f32,
            offset_y: number(shadow, "offset_y", defaults.shadow_offset_y) as f32,
            blur: number(shadow, "blur", defaults.shadow_blur) as f32,
            opacity: number(shadow, "opacity", defaults.shadow_opacity) as f32,
            color: colour(shadow, "color", [0, 0, 0]),
        });
    }
    let mut plan = CompositePlan {
        width: number(request, "width", 1280.0) as u32,
        height: number(request, "height", 720.0) as u32,
        fps: number(request, "fps", 25.0) as u32,
        background_color: colour(request, "background_color", [0, 0, 0]),
        background: text(request, "background"),
        layout: Layout::Custom,
        layers: vec![layer],
    };
    if plan.background.is_none() {
        // A subject with nothing behind it fills the canvas, so the plan
        // takes the size of the source when the request names none.
        let (width, height) = source_size(&plan.layers[0].source)?;
        if request.get("width").is_none() {
            plan.width = width;
        }
        if request.get("height").is_none() {
            plan.height = height;
        }
    }
    let report = render_plan(&plan, Path::new(&output))?;
    Ok(report_to_value(&report))
}

/// Render a stack of layers into a file.
fn composite(request: &Value) -> R<Value> {
    let output = text(request, "output")
        .ok_or_else(|| "The composite names no output".to_string())?;
    let plan = plan_from(request)?;
    let report = render_plan(&plan, Path::new(&output))?;
    Ok(report_to_value(&report))
}

/// Render a transition between two clips into a file.
fn transition(request: &Value) -> R<Value> {
    let first = text(request, "first")
        .ok_or_else(|| "The transition names no first clip".to_string())?;
    let second = text(request, "second")
        .ok_or_else(|| "The transition names no second clip".to_string())?;
    let output = text(request, "output")
        .ok_or_else(|| "The transition names no output".to_string())?;
    let spec = transition_from(request)?;
    let report = render_transition(&first, &second, &spec, request, Path::new(&output))?;
    Ok(report_to_value(&report))
}

/// The report of a finished job as the bridge hands it over.
fn report_to_value(report: &RenderReport) -> Value {
    json!({
        "output": report.output.to_string_lossy(),
        "frames": report.frames,
        "width": report.width,
        "height": report.height,
        "fps": report.fps,
        "audio": report.audio.iter().map(|track| json!({
            "language": track.language,
            "name": track.name,
            "codec": track.codec,
        })).collect::<Vec<Value>>(),
    })
}

/// Read a whole plan out of a request.
fn plan_from(request: &Value) -> R<CompositePlan> {
    let defaults = defaults_from(request)?;
    let layers = match request.get("layers") {
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(index, item)| layer_from(item, index, &defaults))
            .collect::<R<Vec<LayerSpec>>>()?,
        _ => return Err("The composite holds no layers".into()),
    };
    if layers.is_empty() {
        return Err("The composite holds no layers".into());
    }
    let mut plan = CompositePlan {
        width: number(request, "width", 1280.0) as u32,
        height: number(request, "height", 720.0) as u32,
        fps: number(request, "fps", 25.0) as u32,
        background_color: colour(request, "background_color", [0, 0, 0]),
        background: text(request, "background"),
        layout: Layout::Custom,
        layers,
    };
    if let Some(name) = request.get("layout").and_then(Value::as_str) {
        plan.layout = match name {
            "custom" => Layout::Custom,
            "side_by_side" => Layout::SideBySide,
            "top_bottom" => Layout::TopBottom,
            "grid_2x2" => Layout::Grid2x2,
            other => return Err(format!("There is no layout called {other}")),
        };
    }
    if plan.width == 0 || plan.height == 0 {
        return Err("The composite holds no size".into());
    }
    if plan.fps == 0 {
        plan.fps = 25;
    }
    Ok(plan)
}

/// The values a plan falls back on, read out of the request.
fn defaults_from(request: &Value) -> R<Defaults> {
    let mut defaults = Defaults::default();
    if let Some(value) = request.get("key.color") {
        defaults.key_color = colour_value(value, defaults.key_color);
    }
    defaults.similarity = number(request, "key.similarity", defaults.similarity as f64) as f32;
    defaults.smoothness = number(request, "key.smoothness", defaults.smoothness as f64) as f32;
    defaults.spill = number(request, "key.spill", defaults.spill as f64) as f32;
    defaults.feather = number(request, "key.feather", defaults.feather as f64) as f32;
    defaults.choke = number(request, "key.choke", defaults.choke as f64) as f32;
    if let Some(name) = request.get("key.distance").and_then(Value::as_str) {
        defaults.key_distance = match name {
            "chebyshev" => KeyDistance::Chebyshev,
            "chroma" => KeyDistance::Chroma,
            other => return Err(format!("There is no key distance called {other}")),
        };
    }
    defaults.luma_threshold =
        number(request, "luma.threshold", defaults.luma_threshold as f64) as f32;
    defaults.luma_softness = number(request, "luma.softness", defaults.luma_softness as f64) as f32;
    if let Some(name) = request.get("luma.range").and_then(Value::as_str) {
        defaults.luma_range = match name {
            "bright" => LumaKeyRange::Bright,
            _ => LumaKeyRange::Dark,
        };
    }
    defaults.luma_inverted = flag(request, "luma.inverted");
    defaults.matte_inverted = flag(request, "matte.inverted");
    defaults.matte_premultiplied = flag(request, "matte.premultiplied");
    defaults.matte_use_luma = flag(request, "matte.use_luma");
    defaults.opacity = number(request, "layer.opacity", defaults.opacity as f64) as f32;
    defaults.scale = number(request, "layer.scale", defaults.scale as f64) as f32;
    defaults.rotation = number(request, "layer.rotation", defaults.rotation as f64) as f32;
    defaults.border_width = number(request, "layer.border_width", defaults.border_width as f64) as f32;
    defaults.shadow_offset_x =
        number(request, "layer.shadow_offset_x", defaults.shadow_offset_x as f64) as f32;
    defaults.shadow_offset_y =
        number(request, "layer.shadow_offset_y", defaults.shadow_offset_y as f64) as f32;
    defaults.shadow_blur = number(request, "layer.shadow_blur", defaults.shadow_blur as f64) as f32;
    defaults.shadow_opacity =
        number(request, "layer.shadow_opacity", defaults.shadow_opacity as f64) as f32;
    if let Some(name) = request.get("blend_mode").and_then(Value::as_str) {
        if let Some(mode) = BlendMode::parse(name) {
            defaults.blend = mode;
        }
    }
    Ok(defaults)
}

/// Read one layer out of a request.
fn layer_from(value: &Value, index: usize, defaults: &Defaults) -> R<LayerSpec> {
    let source = text(value, "source")
        .ok_or_else(|| format!("The layer at {index} names no source"))?;
    let mut layer = LayerSpec {
        id: text(value, "id").unwrap_or_else(|| format!("layer{index}")),
        source,
        scale: [defaults.scale, defaults.scale],
        rotation: defaults.rotation,
        opacity: defaults.opacity,
        blend: defaults.blend,
        ..LayerSpec::default()
    };
    if let Some(position) = value.get("position").and_then(Value::as_array) {
        if position.len() >= 2 {
            layer.position = [
                position[0].as_f64().unwrap_or(0.0) as f32,
                position[1].as_f64().unwrap_or(0.0) as f32,
            ];
        }
    }
    if let Some(scale) = value.get("scale").and_then(Value::as_array) {
        if scale.len() >= 2 {
            layer.scale = [
                scale[0].as_f64().unwrap_or(1.0) as f32,
                scale[1].as_f64().unwrap_or(1.0) as f32,
            ];
        }
    }
    layer.rotation = number(value, "rotation", layer.rotation as f64) as f32;
    layer.opacity = number(value, "opacity", layer.opacity as f64) as f32;
    if let Some(name) = value.get("blend").and_then(Value::as_str) {
        layer.blend = BlendMode::parse(name)
            .ok_or_else(|| format!("There is no blend mode called {name}"))?;
    }
    if let Some(crop) = value.get("crop").and_then(Value::as_array) {
        if crop.len() >= 4 {
            layer.crop = Some([
                crop[0].as_f64().unwrap_or(0.0) as f32,
                crop[1].as_f64().unwrap_or(0.0) as f32,
                crop[2].as_f64().unwrap_or(1.0) as f32,
                crop[3].as_f64().unwrap_or(1.0) as f32,
            ]);
        }
    }
    if let Some(key) = value.get("key") {
        layer.key = Some(key_from(key, defaults)?);
    }
    if let Some(matte) = value.get("matte") {
        layer.matte = Some(MatteSpec {
            layer: text(matte, "layer"),
            source: text(matte, "source"),
            inverted: flag(matte, "inverted") || defaults.matte_inverted,
            premultiplied: flag(matte, "premultiplied") || defaults.matte_premultiplied,
            use_luma: flag(matte, "use_luma") || defaults.matte_use_luma,
        });
    }
    if let Some(border) = value.get("border") {
        layer.border = Some(BorderSpec {
            width: number(border, "width", defaults.border_width) as f32,
            color: colour(border, "color", [255, 255, 255]),
        });
    }
    if let Some(shadow) = value.get("shadow") {
        layer.shadow = Some(ShadowSpec {
            offset_x: number(shadow, "offset_x", defaults.shadow_offset_x) as f32,
            offset_y: number(shadow, "offset_y", defaults.shadow_offset_y) as f32,
            blur: number(shadow, "blur", defaults.shadow_blur) as f32,
            opacity: number(shadow, "opacity", defaults.shadow_opacity) as f32,
            color: colour(shadow, "color", [0, 0, 0]),
        });
    }
    if let Some(visible) = value.get("visible").and_then(Value::as_bool) {
        layer.visible = visible;
    }
    Ok(layer)
}

/// Read a key out of a request.
fn key_from(value: &Value, defaults: &Defaults) -> R<KeySpec> {
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .unwrap_or("chroma")
        .to_string();
    match kind.as_str() {
        "chroma" => {
            let color = colour_value(
                value.get("color").unwrap_or(&Value::Null),
                defaults.key_color,
            );
            let similarity = number(value, "similarity", defaults.similarity as f64) as f32;
            let smoothness = number(value, "smoothness", defaults.smoothness as f64) as f32;
            let distance = match value.get("distance").and_then(Value::as_str) {
                Some("chebyshev") => KeyDistance::Chebyshev,
                Some("chroma") | None => defaults.key_distance,
                Some(other) => return Err(format!("There is no key distance called {other}")),
            };
            let mut settings = match distance {
                KeyDistance::Chebyshev => {
                    ChromaKeySettings::chebyshev(color, similarity, smoothness)
                }
                KeyDistance::Chroma => ChromaKeySettings {
                    color,
                    similarity,
                    smoothness,
                    ..ChromaKeySettings::default()
                },
            };
            settings.spill = number(value, "spill", defaults.spill as f64) as f32;
            settings.feather = number(value, "feather", defaults.feather as f64) as f32;
            settings.choke = number(value, "choke", defaults.choke as f64) as f32;
            Ok(KeySpec::Chroma(settings))
        }
        "luma" => Ok(KeySpec::Luma(LumaKeySettings {
            threshold: number(value, "threshold", defaults.luma_threshold as f64) as f32,
            softness: number(value, "softness", defaults.luma_softness as f64) as f32,
            range: match value.get("range").and_then(Value::as_str) {
                Some("bright") => LumaKeyRange::Bright,
                Some("dark") | None => defaults.luma_range,
                Some(other) => return Err(format!("There is no luma range called {other}")),
            },
            inverted: flag(value, "inverted") || defaults.luma_inverted,
        })),
        other => Err(format!("There is no key called {other}")),
    }
}

/// Read a transition out of a request.
fn transition_from(request: &Value) -> R<TransitionSpec> {
    let mut spec = TransitionSpec::default();
    let kind = request
        .get("transition.kind")
        .and_then(Value::as_str)
        .or_else(|| request.get("kind").and_then(Value::as_str))
        .unwrap_or("cross_dissolve")
        .to_string();
    spec.kind = match kind.as_str() {
        "cross_dissolve" | "fade" | "dissolve" => TransitionKind::CrossDissolve,
        "dip_to_black" => TransitionKind::DipToBlack,
        "dip_to_white" => TransitionKind::DipToWhite,
        "wipe" => TransitionKind::Wipe,
        "slide" => TransitionKind::Slide,
        "push" => TransitionKind::Push,
        "iris" | "circle" => TransitionKind::Iris,
        other => return Err(format!("There is no transition called {other}")),
    };
    if let Some(name) = request
        .get("transition.direction")
        .and_then(Value::as_str)
        .or_else(|| request.get("direction").and_then(Value::as_str))
    {
        spec.direction = TransitionDirection::parse(name)
            .ok_or_else(|| format!("There is no direction called {name}"))?;
    }
    spec.duration_ms = number(
        request,
        "transition.duration_ms",
        f64::from(spec.duration_ms),
    ) as u32;
    if let Some(name) = request
        .get("transition.easing")
        .and_then(Value::as_str)
        .or_else(|| request.get("easing").and_then(Value::as_str))
    {
        spec.easing = Easing::parse(name)
            .ok_or_else(|| format!("There is no easing called {name}"))?;
    }
    spec.softness = number(
        request,
        "transition.softness",
        f64::from(spec.softness),
    ) as f32;
    if let Some(open) = request
        .get("transition.iris_open")
        .and_then(Value::as_bool)
        .or_else(|| request.get("iris_open").and_then(Value::as_bool))
    {
        spec.iris_open = open;
    }
    Ok(spec)
}

/// The size of the picture a file holds.
fn source_size(path: &str) -> R<(u32, u32)> {
    let tracks = mp4::read_tracks(Path::new(path))?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("The file {path} has no picture track"))?;
    if video.width == 0 || video.height == 0 {
        return Err(format!("The file {path} holds no picture"));
    }
    Ok((video.width, video.height))
}

/// A clip read back from a file, one picture at a time.
struct Clip {
    track: mp4::Mp4Track,
    file: File,
    decoder: BaselineH264Decoder,
    next: usize,
}

impl Clip {
    /// Open a file and prepare to read its pictures.
    fn open(path: &Path) -> R<Self> {
        let tracks = mp4::read_tracks(path)?;
        let video = tracks
            .iter()
            .find(|track| track.is_video())
            .ok_or_else(|| format!("The file {} has no picture track", path.display()))?;
        if video.codec != "avc1" {
            return Err(format!(
                "The file {} does not hold H.264 video",
                path.display()
            ));
        }
        let decoder = BaselineH264Decoder::from_avcc(&video.avcc_record)?;
        let file = File::open(path)
            .map_err(|error| format!("Cannot read the file {}: {error}", path.display()))?;
        Ok(Self {
            track: video.clone(),
            file,
            decoder,
            next: 0,
        })
    }

    /// The number of pictures the clip holds.
    fn frames(&self) -> usize {
        self.track.sizes.len()
    }

    /// The picture at the given index, as red, green, blue and alpha bytes.
    fn picture(&mut self, index: usize) -> R<(u32, u32, Vec<u8>)> {
        let count = self.frames();
        if count == 0 {
            return Err("The file holds no pictures".into());
        }
        let wanted = index.min(count - 1);
        if wanted < self.next {
            // The decoder holds the pictures it has already read, so a look
            // back means starting again.
            self.decoder = BaselineH264Decoder::from_avcc(&self.track.avcc_record)?;
            self.next = 0;
        }
        let mut frame = None;
        while self.next <= wanted {
            let sample = mp4::read_sample(&mut self.file, &self.track, self.next)?;
            let decoded = self.decoder.decode_avcc_sample(&sample)?;
            self.next += 1;
            frame = Some(decoded);
        }
        let frame = frame.ok_or("The file holds no pictures")?;
        let width = frame.width as u32;
        let height = frame.height as u32;
        let colour = color::yuv420p_to_rgb24(&frame.y, &frame.u, &frame.v, frame.width, frame.height)?;
        let mut pixels = Vec::with_capacity(colour.len() / 3 * 4);
        for pixel in colour.chunks_exact(3) {
            pixels.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
        }
        Ok((width, height, pixels))
    }
}

/// Draw a whole plan into a file.
fn render_plan(plan: &CompositePlan, output: &Path) -> R<RenderReport> {
    let mut background: Option<Clip> = match &plan.background {
        Some(path) => Some(Clip::open(Path::new(path))?),
        None => None,
    };
    let mut layers: Vec<Clip> = Vec::new();
    for layer in &plan.layers {
        layers.push(Clip::open(Path::new(&layer.source))?);
    }
    // A matte that comes from a file of its own is read from that file.
    let mut matte_clips: Vec<(String, Clip)> = Vec::new();
    for layer in &plan.layers {
        let Some(matte) = &layer.matte else {
            continue;
        };
        let Some(path) = &matte.source else {
            continue;
        };
        if matte_clips.iter().any(|(name, _)| name == path) {
            continue;
        }
        matte_clips.push((path.clone(), Clip::open(Path::new(path))?));
    }
    let frames = frame_count(plan, &mut background, &mut layers);
    let mut writer = Mp4Writer::create(
        output,
        plan.width,
        plan.height,
        plan.fps,
        &MediaTags::default(),
        &[],
    )?;
    let mut encoder = RealH264Encoder::new(
        plan.width as usize,
        plan.height as usize,
        plan.fps,
        4_000,
    );
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut pictures = 0u32;
    for index in 0..frames {
        let canvas = draw_frame(
            plan,
            index,
            &mut background,
            &mut layers,
            &mut matte_clips,
        )?;
        let (y, u, v) = color::rgb24_to_yuv420p(
            &packed_colour(&canvas),
            plan.width as usize,
            plan.height as usize,
        )?;
        let pts_us = u64::from(pictures) * 1_000_000 / u64::from(plan.fps.max(1));
        let keyframe = pictures % 15 == 0;
        let (frame, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        writer.write_video_sample(&frame.avcc_sample, frame.keyframe)?;
        pictures += 1;
    }
    let audio = copy_audio(plan, output, &mut writer)?;
    writer.finish()?;
    Ok(RenderReport {
        output: output.to_path_buf(),
        frames: pictures,
        width: plan.width,
        height: plan.height,
        fps: plan.fps,
        audio,
    })
}

/// The number of pictures the finished file holds.
fn frame_count(plan: &CompositePlan, background: &mut Option<Clip>, layers: &mut [Clip]) -> usize {
    if let Some(clip) = background {
        return clip.frames();
    }
    for (index, layer) in plan.layers.iter().enumerate() {
        if layer.visible {
            return layers[index].frames();
        }
    }
    1
}

/// Draw one picture of the plan.
fn draw_frame(
    plan: &CompositePlan,
    index: usize,
    background: &mut Option<Clip>,
    layers: &mut [Clip],
    matte_clips: &mut [(String, Clip)],
) -> R<Vec<u8>> {
    let mut canvas = vec![0u8; (plan.width as usize) * (plan.height as usize) * 4];
    if let Some(clip) = background {
        let (width, height, pixels) = clip.picture(index)?;
        let scaled = scale_picture(&pixels, width, height, plan.width, plan.height)?;
        for (target, source) in canvas.chunks_exact_mut(4).zip(scaled.chunks_exact(4)) {
            target.copy_from_slice(source);
        }
    } else {
        for pixel in canvas.chunks_exact_mut(4) {
            pixel[0] = plan.background_color[0];
            pixel[1] = plan.background_color[1];
            pixel[2] = plan.background_color[2];
            pixel[3] = 255;
        }
    }
    // The layers that other layers take their matte from are drawn first, so
    // the matte of each frame is ready before it is needed.
    let mut mattes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (path, clip) in matte_clips.iter_mut() {
        let (width, height, pixels) = clip.picture(index)?;
        let plane = matte_plane(&pixels, width, height, false);
        mattes.insert(path.clone(), plane);
    }
    let mut pictures: Vec<Option<(u32, u32, Vec<u8>)>> = Vec::new();
    for (position, layer) in plan.layers.iter().enumerate() {
        if !layer.visible {
            pictures.push(None);
            continue;
        }
        let (width, height, pixels) = layers[position].picture(index)?;
        pictures.push(Some((width, height, pixels)));
    }
    for (position, layer) in plan.layers.iter().enumerate() {
        let Some((width, height, pixels)) = pictures[position].clone() else {
            continue;
        };
        if matte_names_are_used(&plan.layers, &layer.id) {
            // The key of the layer is applied first, so the transparency it
            // makes is the matte the layers behind it show through.
            let mut working = pixels;
            let keyed = layer.key.is_some();
            apply_layer_key(&mut working, width, height, layer.key.as_ref());
            let plane = matte_plane(&working, width, height, keyed);
            mattes.insert(layer.id.clone(), plane);
        }
    }
    let cells = layout_cells(plan);
    for (position, layer) in plan.layers.iter().enumerate() {
        if !layer.visible {
            continue;
        }
        let Some((width, height, pixels)) = pictures[position].clone() else {
            continue;
        };
        let mut working = pixels;
        apply_layer_key(&mut working, width, height, layer.key.as_ref());
        if let Some(matte) = &layer.matte {
            apply_layer_matte(&mut working, width, height, matte, &mattes);
        }
        let (mut placed, placed_width, placed_height, x, y) =
            place_layer(&working, width, height, layer, cells[position])?;
        draw_shadow(
            &mut canvas,
            plan.width,
            plan.height,
            &placed,
            placed_width,
            placed_height,
            x,
            y,
            layer.shadow.as_ref(),
        );
        draw_border(&mut placed, placed_width, placed_height, layer.border.as_ref());
        blend_layer(
            &mut canvas,
            plan.width,
            plan.height,
            &placed,
            placed_width,
            placed_height,
            x,
            y,
            layer.opacity,
            layer.blend,
        );
    }
    Ok(canvas)
}

/// The name of the layer a matte comes from, when it names one.
fn matte_names_are_used(layers: &[LayerSpec], id: &str) -> bool {
    layers.iter().any(|layer| {
        layer
            .matte
            .as_ref()
            .map(|matte| matte.layer.as_deref() == Some(id))
            .unwrap_or(false)
    })
}

/// The matte a layer shows through, as one byte per pixel.
///
/// The matte comes from the transparency of the layer it names. A layer that
/// holds no transparency of its own is taken as a shape instead: the light
/// of its picture is the matte, so a clip of black and white masks the
/// layer behind it.
fn matte_plane(pixels: &[u8], width: u32, height: u32, keyed: bool) -> Vec<u8> {
    let mut plane = Vec::with_capacity((width as usize) * (height as usize));
    for pixel in pixels.chunks_exact(4) {
        plane.push(if keyed {
            pixel[3]
        } else {
            let colour = Rgb::new(
                f32::from(pixel[0]) / 255.0,
                f32::from(pixel[1]) / 255.0,
                f32::from(pixel[2]) / 255.0,
            );
            (colour.luma() * 255.0).round().clamp(0.0, 255.0) as u8
        });
    }
    plane
}

/// Apply the key of a layer to its picture.
fn apply_layer_key(pixels: &mut [u8], width: u32, height: u32, key: Option<&KeySpec>) {
    match key {
        Some(KeySpec::Chroma(settings)) => keying::key_chroma(pixels, width, height, settings),
        Some(KeySpec::Luma(settings)) => keying::key_luma(pixels, settings),
        None => {}
    }
}

/// Apply the matte of a layer to its picture.
fn apply_layer_matte(
    pixels: &mut [u8],
    width: u32,
    height: u32,
    matte: &MatteSpec,
    mattes: &BTreeMap<String, Vec<u8>>,
) {
    if matte.premultiplied {
        keying::unpremultiply(pixels);
    }
    let plane = matte
        .layer
        .as_ref()
        .and_then(|name| mattes.get(name))
        .or_else(|| matte.source.as_ref().and_then(|path| mattes.get(path)));
    let Some(plane) = plane else {
        return;
    };
    let luma = matte.use_luma;
    let count = (width as usize) * (height as usize);
    for index in 0..count.min(plane.len()) {
        let value = if luma {
            let pixel = &pixels[index * 4..index * 4 + 3];
            let colour = Rgb::new(
                f32::from(pixel[0]) / 255.0,
                f32::from(pixel[1]) / 255.0,
                f32::from(pixel[2]) / 255.0,
            );
            (colour.luma() * 255.0).round().clamp(0.0, 255.0) as u8
        } else {
            plane[index]
        };
        let value = if matte.inverted { 255 - value } else { value };
        let alpha = u32::from(pixels[index * 4 + 3]);
        pixels[index * 4 + 3] = ((alpha * u32::from(value)) / 255) as u8;
    }
}

/// The place and the size of each layer, laid out as the plan asks.
///
/// A layer that the plan places itself has no cell, so it keeps the place
/// and the size its own numbers give it.
fn layout_cells(plan: &CompositePlan) -> Vec<Option<(i32, i32, u32, u32)>> {
    let width = plan.width;
    let height = plan.height;
    let count = plan.layers.len();
    let mut cells = Vec::with_capacity(count);
    match plan.layout {
        Layout::Custom => {
            for _ in 0..count {
                cells.push(None);
            }
        }
        Layout::SideBySide => {
            let columns = count.max(1) as u32;
            let cell_width = width / columns;
            for index in 0..count {
                cells.push(Some((
                    index as i32 * cell_width as i32,
                    0,
                    cell_width,
                    height,
                )));
            }
        }
        Layout::TopBottom => {
            let rows = count.max(1) as u32;
            let cell_height = height / rows;
            for index in 0..count {
                cells.push(Some((
                    0,
                    index as i32 * cell_height as i32,
                    width,
                    cell_height,
                )));
            }
        }
        Layout::Grid2x2 => {
            let cell_width = width / 2;
            let cell_height = height / 2;
            for index in 0..count {
                let column = (index % 2) as i32;
                let row = (index / 2) as i32;
                cells.push(Some((
                    column * cell_width as i32,
                    row * cell_height as i32,
                    cell_width,
                    cell_height,
                )));
            }
        }
    }
    cells
}

/// Place a layer on the canvas and return its picture and where it goes.
fn place_layer(
    pixels: &[u8],
    width: u32,
    height: u32,
    layer: &LayerSpec,
    cell: Option<(i32, i32, u32, u32)>,
) -> R<(Vec<u8>, u32, u32, i32, i32)> {
    let mut transform = Transform {
        position: Vec2::ZERO,
        scale: Vec2::new(layer.scale[0], layer.scale[1]),
        rotation_degrees: layer.rotation,
        crop: None,
        pad: None,
        bounds: crate::studio_compositor::Alignment::TopLeft,
    };
    if let Some(crop) = &layer.crop {
        let x = (crop[0].clamp(0.0, 1.0) * width as f32).round() as i32;
        let y = (crop[1].clamp(0.0, 1.0) * height as f32).round() as i32;
        let crop_width = (crop[2].clamp(0.0, 1.0) * width as f32).round() as u32;
        let crop_height = (crop[3].clamp(0.0, 1.0) * height as f32).round() as u32;
        transform.crop = Some(Rect {
            x,
            y,
            width: crop_width.max(1),
            height: crop_height.max(1),
        });
    }
    let frame = Frame::from_rgba_bytes(width, height, PixelFormat::Rgba8, pixels)?;
    let placed = apply_transform(&frame, &transform)?;
    let mut result = placed.to_rgba();
    let mut placed_width = placed.width;
    let mut placed_height = placed.height;
    let mut x = layer.position[0].round() as i32;
    let mut y = layer.position[1].round() as i32;
    if let Some((cell_x, cell_y, cell_width, cell_height)) = cell {
        // The layer fills the cell of the canvas it was given, so it is
        // scaled to fit the cell and centred in it.
        let fit = (cell_width as f32 / placed_width.max(1) as f32)
            .min(cell_height as f32 / placed_height.max(1) as f32);
        let target_width = ((placed_width as f32 * fit).round() as u32).max(1);
        let target_height = ((placed_height as f32 * fit).round() as u32).max(1);
        result = resize_pixels(
            &result,
            placed_width,
            placed_height,
            target_width,
            target_height,
        )?;
        placed_width = target_width;
        placed_height = target_height;
        x = cell_x + (cell_width as i32 - placed_width as i32) / 2;
        y = cell_y + (cell_height as i32 - placed_height as i32) / 2;
    }
    Ok((result, placed_width, placed_height, x, y))
}

/// Scale a picture to a new size.
fn scale_picture(pixels: &[u8], width: u32, height: u32, to_width: u32, to_height: u32) -> R<Vec<u8>> {
    resize_pixels(pixels, width, height, to_width, to_height)
}

/// Draw the shadow a layer casts on what lies below it.
fn draw_shadow(
    canvas: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
    layer: &[u8],
    width: u32,
    height: u32,
    x: i32,
    y: i32,
    shadow: Option<&ShadowSpec>,
) {
    let Some(shadow) = shadow else {
        return;
    };
    if shadow.opacity <= 0.0 {
        return;
    }
    let mut mask = vec![0u8; (width as usize) * (height as usize)];
    for (index, pixel) in layer.chunks_exact(4).enumerate() {
        mask[index] = if pixel[3] > 0 { 255 } else { 0 };
    }
    if shadow.blur > 0.0 {
        keying::feather_alpha_mask(&mut mask, width, height, shadow.blur);
    }
    let offset_x = x + shadow.offset_x.round() as i32;
    let offset_y = y + shadow.offset_y.round() as i32;
    for row in 0..height as i32 {
        for column in 0..width as i32 {
            let canvas_x = offset_x + column;
            let canvas_y = offset_y + row;
            if canvas_x < 0 || canvas_y < 0 {
                continue;
            }
            if canvas_x >= canvas_width as i32 || canvas_y >= canvas_height as i32 {
                continue;
            }
            let value = mask[(row as usize) * (width as usize) + column as usize];
            if value == 0 {
                continue;
            }
            let alpha = (f32::from(value) / 255.0 * shadow.opacity.clamp(0.0, 1.0)).min(1.0);
            let at = (canvas_y as usize * canvas_width as usize + canvas_x as usize) * 4;
            let below = [
                canvas[at],
                canvas[at + 1],
                canvas[at + 2],
                canvas[at + 3],
            ];
            let above = [
                shadow.color[0],
                shadow.color[1],
                shadow.color[2],
                (alpha * 255.0).round() as u8,
            ];
            let out = blend_pixel(below, above, BlendMode::Normal, 1.0);
            canvas[at..at + 4].copy_from_slice(&out);
        }
    }
}

/// Draw the border around a layer.
fn draw_border(layer: &mut [u8], width: u32, height: u32, border: Option<&BorderSpec>) {
    let Some(border) = border else {
        return;
    };
    let radius = border.width.round() as i32;
    if radius <= 0 {
        return;
    }
    let count = (width as usize) * (height as usize);
    let mut mask = vec![0u8; count];
    for (index, pixel) in layer.chunks_exact(4).enumerate() {
        mask[index] = if pixel[3] > 0 { 255 } else { 0 };
    }
    let grown = keying::grow_mask(&mask, width, height, radius);
    for index in 0..count {
        if grown[index] > 0 && mask[index] == 0 {
            let at = index * 4;
            layer[at] = border.color[0];
            layer[at + 1] = border.color[1];
            layer[at + 2] = border.color[2];
            layer[at + 3] = 255;
        }
    }
}

/// Lay a layer over the canvas.
fn blend_layer(
    canvas: &mut [u8],
    canvas_width: u32,
    canvas_height: u32,
    layer: &[u8],
    width: u32,
    height: u32,
    offset_x: i32,
    offset_y: i32,
    opacity: f32,
    mode: BlendMode,
) {
    for y in 0..height as i32 {
        let canvas_y = offset_y + y;
        if canvas_y < 0 || canvas_y >= canvas_height as i32 {
            continue;
        }
        for x in 0..width as i32 {
            let canvas_x = offset_x + x;
            if canvas_x < 0 || canvas_x >= canvas_width as i32 {
                continue;
            }
            let source_at = (y as usize * width as usize + x as usize) * 4;
            let above = [
                layer[source_at],
                layer[source_at + 1],
                layer[source_at + 2],
                layer[source_at + 3],
            ];
            let canvas_at = (canvas_y as usize * canvas_width as usize + canvas_x as usize) * 4;
            let below = [
                canvas[canvas_at],
                canvas[canvas_at + 1],
                canvas[canvas_at + 2],
                canvas[canvas_at + 3],
            ];
            let out = blend_pixel(below, above, mode, opacity);
            canvas[canvas_at..canvas_at + 4].copy_from_slice(&out);
        }
    }
}

/// Copy the sound of the first layer into the finished file.
///
/// Every sound track of the source is carried across as it stands, with the
/// language and the name of each track kept, so nothing is dropped.
fn copy_audio(
    plan: &CompositePlan,
    output: &Path,
    writer: &mut Mp4Writer,
) -> R<Vec<AudioReport>> {
    let Some(layer) = plan.layers.iter().find(|layer| layer.visible) else {
        return Ok(Vec::new());
    };
    let path = Path::new(&layer.source);
    let tracks = mp4::read_tracks(path)?;
    let mut reports = Vec::new();
    for track in tracks.iter().filter(|track| !track.is_video()) {
        let spec = if track.is_ac3 {
            AudioTrackSpec::ac3(
                track.name.clone(),
                track.language_iso639_2,
                track.sample_rate,
                track.channels,
            )
        } else {
            AudioTrackSpec::aac(
                track.name.clone(),
                track.language_iso639_2,
                track.sample_rate,
                track.channels,
                track.audio_specific_config,
            )
        };
        let index = writer.add_audio(spec);
        let samples_per_channel = if track.sizes.is_empty() {
            1024
        } else {
            (track.duration_ticks / track.sizes.len() as u64).max(1) as u32
        };
        writer.set_audio_frame_samples(index, samples_per_channel);
        let mut file = File::open(path)
            .map_err(|error| format!("Cannot read the file {}: {error}", path.display()))?;
        for sample_index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, sample_index)?;
            writer.write_audio_sample(index, &sample)?;
        }
        reports.push(AudioReport {
            language: String::from_utf8_lossy(&track.language_iso639_2).into_owned(),
            name: track.name.clone(),
            codec: if track.is_ac3 { "ac-3".to_string() } else { "aac".to_string() },
        });
    }
    let _ = output;
    Ok(reports)
}

/// Draw a transition between two clips into a file.
fn render_transition(
    first: &str,
    second: &str,
    spec: &TransitionSpec,
    request: &Value,
    output: &Path,
) -> R<RenderReport> {
    let mut left = Clip::open(Path::new(first))?;
    let mut right = Clip::open(Path::new(second))?;
    let width = number(request, "width", 0.0) as u32;
    let height = number(request, "height", 0.0) as u32;
    let (width, height) = if width == 0 || height == 0 {
        (left.track.width, left.track.height)
    } else {
        (width, height)
    };
    let fps = number(request, "fps", 25.0).max(1.0) as u32;
    let left_frames = left.frames();
    let right_frames = right.frames();
    let transition_frames = ((u64::from(spec.duration_ms) * u64::from(fps)) / 1000).max(1) as usize;
    let transition_frames = transition_frames.min(left_frames.max(1)).min(right_frames.max(1));
    let total = left_frames + right_frames - transition_frames;
    let mut writer = Mp4Writer::create(output, width, height, fps, &MediaTags::default(), &[])?;
    let mut encoder = RealH264Encoder::new(width as usize, height as usize, fps, 4_000);
    writer.set_video_config(encoder.avcc_record());
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut pictures = 0u32;
    for index in 0..total {
        let canvas = if index < left_frames - transition_frames {
            let (_, _, pixels) = left.picture(index)?;
            fit_canvas(&pixels, left.track.width, left.track.height, width, height)?
        } else if index < left_frames {
            let step = index - (left_frames - transition_frames);
            let progress = (step as f32 + 1.0) / (transition_frames as f32 + 1.0);
            let (_, _, from) = left.picture(left_frames - transition_frames + step)?;
            let (_, _, to) = right.picture(step)?;
            let from = fit_canvas(&from, left.track.width, left.track.height, width, height)?;
            let to = fit_canvas(&to, right.track.width, right.track.height, width, height)?;
            blend_transition(&from, &to, width, height, spec, progress)?
        } else {
            let step = index - left_frames;
            let (_, _, pixels) = right.picture(step)?;
            fit_canvas(&pixels, right.track.width, right.track.height, width, height)?
        };
        let (y, u, v) =
            color::rgb24_to_yuv420p(&packed_colour(&canvas), width as usize, height as usize)?;
        let pts_us = u64::from(pictures) * 1_000_000 / u64::from(fps);
        let keyframe = pictures % 15 == 0;
        let (frame, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        writer.write_video_sample(&frame.avcc_sample, frame.keyframe)?;
        pictures += 1;
    }
    let audio = copy_transition_audio(first, second, transition_frames, fps, &mut writer)?;
    writer.finish()?;
    Ok(RenderReport {
        output: output.to_path_buf(),
        frames: pictures,
        width,
        height,
        fps,
        audio,
    })
}

/// Carry the sound of both clips into the finished file.
///
/// A track of the first clip keeps its own sound and then takes the sound of
/// the second clip, so the sound and the picture stay together. A language
/// that only the second clip carries gets a track of its own.
fn copy_transition_audio(
    first: &str,
    second: &str,
    transition_frames: usize,
    fps: u32,
    writer: &mut Mp4Writer,
) -> R<Vec<AudioReport>> {
    let first_tracks = mp4::read_tracks(Path::new(first))?;
    let second_tracks = mp4::read_tracks(Path::new(second))?;
    let mut reports = Vec::new();
    let mut second_used = vec![false; second_tracks.len()];
    for track in first_tracks.iter().filter(|track| !track.is_video()) {
        let spec = audio_spec(track);
        let index = writer.add_audio(spec);
        let samples_per_channel = samples_per_channel(track);
        writer.set_audio_frame_samples(index, samples_per_channel);
        let mut file = File::open(first)
            .map_err(|error| format!("Cannot read the file {first}: {error}"))?;
        for sample_index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, sample_index)?;
            writer.write_audio_sample(index, &sample)?;
        }
        if let Some(position) = second_tracks
            .iter()
            .position(|other| !other.is_video() && other.language_iso639_2 == track.language_iso639_2)
        {
            second_used[position] = true;
            let other = &second_tracks[position];
            let mut file = File::open(second)
                .map_err(|error| format!("Cannot read the file {second}: {error}"))?;
            for sample_index in transition_frames..other.sizes.len() {
                let sample = mp4::read_sample(&mut file, other, sample_index)?;
                writer.write_audio_sample(index, &sample)?;
            }
        }
        reports.push(AudioReport {
            language: String::from_utf8_lossy(&track.language_iso639_2).into_owned(),
            name: track.name.clone(),
            codec: if track.is_ac3 { "ac-3".to_string() } else { "aac".to_string() },
        });
    }
    for (position, track) in second_tracks.iter().enumerate() {
        if track.is_video() || second_used[position] {
            continue;
        }
        let spec = audio_spec(track);
        let index = writer.add_audio(spec);
        let samples_per_channel = samples_per_channel(track);
        writer.set_audio_frame_samples(index, samples_per_channel);
        writer.set_audio_lead_ms(index, lead_ms(transition_frames, fps));
        let mut file = File::open(second)
            .map_err(|error| format!("Cannot read the file {second}: {error}"))?;
        for sample_index in transition_frames..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, sample_index)?;
            writer.write_audio_sample(index, &sample)?;
        }
        reports.push(AudioReport {
            language: String::from_utf8_lossy(&track.language_iso639_2).into_owned(),
            name: track.name.clone(),
            codec: if track.is_ac3 { "ac-3".to_string() } else { "aac".to_string() },
        });
    }
    Ok(reports)
}

/// The writer's description of a sound track.
fn audio_spec(track: &mp4::Mp4Track) -> AudioTrackSpec {
    if track.is_ac3 {
        AudioTrackSpec::ac3(
            track.name.clone(),
            track.language_iso639_2,
            track.sample_rate,
            track.channels,
        )
    } else {
        AudioTrackSpec::aac(
            track.name.clone(),
            track.language_iso639_2,
            track.sample_rate,
            track.channels,
            track.audio_specific_config,
        )
    }
}

/// The number of samples of one channel a sound frame carries.
fn samples_per_channel(track: &mp4::Mp4Track) -> u32 {
    if track.sizes.is_empty() {
        1024
    } else {
        (track.duration_ticks / track.sizes.len() as u64).max(1) as u32
    }
}

/// The time a sound track has to wait before it starts, in milliseconds.
fn lead_ms(transition_frames: usize, fps: u32) -> u64 {
    if fps == 0 {
        return 0;
    }
    (transition_frames as u64 * 1000) / u64::from(fps)
}

/// Fit a picture into the size the finished file uses.
fn fit_canvas(
    pixels: &[u8],
    width: u32,
    height: u32,
    to_width: u32,
    to_height: u32,
) -> R<Vec<u8>> {
    if width == to_width && height == to_height {
        return Ok(pixels.to_vec());
    }
    scale_picture(pixels, width, height, to_width, to_height)
}

/// The colour of a canvas, in the order the encoder takes it.
///
/// A canvas holds red, green, blue and alpha for every pixel, while the
/// encoder takes three bytes for every pixel, so the colour is gathered
/// without the alpha. A pixel that carries no colour of its own is left
/// black, which is what an empty canvas holds.
fn packed_colour(canvas: &[u8]) -> Vec<u8> {
    let mut colour = Vec::with_capacity(canvas.len() / 4 * 3);
    for pixel in canvas.chunks_exact(4) {
        colour.extend_from_slice(&pixel[0..3]);
    }
    colour
}

/// The length of the change the scene engine is asked for, in milliseconds.
///
/// The progress of the change is handed to the engine as a moment of that
/// length, so the pace of the change comes from the easing of the plan and
/// the arithmetic of the change lives in one place.
const SCENE_CHANGE_MS: u64 = 1000;

/// Draw one picture of a transition.
///
/// The two pictures are the last picture of the first clip and the first
/// picture of the second one, and the progress says how far the change has
/// come. Every picture of the change is drawn by the change of scene the
/// program holds, so the arithmetic of a change is written once.
fn blend_transition(
    from: &[u8],
    to: &[u8],
    width: u32,
    height: u32,
    spec: &TransitionSpec,
    progress: f32,
) -> R<Vec<u8>> {
    let eased = spec.easing.apply(progress).clamp(0.0, 1.0);
    let from_picture = scene_transitions::Picture::from_rgba8(width, height, from)?;
    let to_picture = scene_transitions::Picture::from_rgba8(width, height, to)?;
    let change = scene_transitions::SceneChange::new(
        from_picture,
        to_picture,
        scene_transitions::Transition::new(scene_kind(spec, width, height)?, SCENE_CHANGE_MS),
    )?;
    let elapsed = (eased * SCENE_CHANGE_MS as f32).round() as u64;
    Ok(change.render(elapsed).to_rgba8())
}

/// The change of scene the plan asks for, in the words the scene engine
/// holds.
fn scene_kind(
    spec: &TransitionSpec,
    width: u32,
    height: u32,
) -> R<scene_transitions::TransitionKind> {
    let direction = scene_transitions::Direction::parse(spec.direction.name())
        .ok_or_else(|| format!("There is no direction called {}", spec.direction.name()))?;
    let softness = (spec.softness.clamp(0.0, 1.0) * width.max(height) as f32).round() as u32;
    Ok(match spec.kind {
        TransitionKind::CrossDissolve => scene_transitions::TransitionKind::CrossFade,
        TransitionKind::DipToBlack => scene_transitions::TransitionKind::FadeToColor {
            color: scene_transitions::Color::new(0, 0, 0, scene_transitions::FULL_SCALE),
        },
        TransitionKind::DipToWhite => scene_transitions::TransitionKind::FadeToColor {
            color: scene_transitions::Color::new(
                scene_transitions::FULL_SCALE,
                scene_transitions::FULL_SCALE,
                scene_transitions::FULL_SCALE,
                scene_transitions::FULL_SCALE,
            ),
        },
        TransitionKind::Wipe => scene_transitions::TransitionKind::Swipe {
            direction,
            softness_px: softness,
        },
        TransitionKind::Slide => scene_transitions::TransitionKind::SlideOver { direction },
        TransitionKind::Push => scene_transitions::TransitionKind::Slide { direction },
        TransitionKind::Iris => scene_transitions::TransitionKind::Iris {
            open: spec.iris_open,
            softness_px: softness,
        },
    })
}

/// The value of a field of a request.
fn number<T: Into<f64>>(value: &Value, name: &str, default: T) -> f64 {
    value
        .get(name)
        .and_then(Value::as_f64)
        .unwrap_or_else(|| default.into())
}

/// The text of a field of a request.
fn text(value: &Value, name: &str) -> Option<String> {
    value
        .get(name)
        .and_then(Value::as_str)
        .map(|text| text.to_string())
}

/// The truth of a field of a request.
fn flag(value: &Value, name: &str) -> bool {
    value
        .get(name)
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

/// The colour of a field of a request.
fn colour(value: &Value, name: &str, default: [u8; 3]) -> [u8; 3] {
    match value.get(name) {
        Some(found) => colour_value(found, default),
        None => default,
    }
}

/// A colour, written as three numbers or as the name of one.
///
/// The name is either one of the colours a green screen or a blue screen is
/// made of, or the six digits of a colour with a sharp in front of them.
pub fn colour_value(value: &Value, default: [u8; 3]) -> [u8; 3] {
    if let Some(items) = value.as_array() {
        if items.len() >= 3 {
            let mut out = default;
            for channel in 0..3 {
                out[channel] = items[channel].as_u64().unwrap_or(0).min(255) as u8;
            }
            return out;
        }
        return default;
    }
    let Some(name) = value.as_str() else {
        return default;
    };
    named_colour(name).unwrap_or(default)
}

/// The colour a name stands for.
pub fn named_colour(name: &str) -> Option<[u8; 3]> {
    let lowered = name.trim().to_ascii_lowercase();
    let known = match lowered.as_str() {
        "green" => [0, 255, 0],
        "blue" => [0, 0, 255],
        "red" => [255, 0, 0],
        "magenta" => [255, 0, 255],
        "cyan" => [0, 255, 255],
        "yellow" => [255, 255, 0],
        "white" => [255, 255, 255],
        "black" => [0, 0, 0],
        "grey" | "gray" => [128, 128, 128],
        _ => return hex_colour(&lowered),
    };
    Some(known)
}

/// The colour six hexadecimal digits stand for.
fn hex_colour(text: &str) -> Option<[u8; 3]> {
    let digits = text.strip_prefix('#').unwrap_or(text);
    if digits.len() != 6 || !digits.chars().all(|character| character.is_ascii_hexdigit()) {
        return None;
    }
    let mut out = [0u8; 3];
    for channel in 0..3 {
        let part = &digits[channel * 2..channel * 2 + 2];
        out[channel] = u8::from_str_radix(part, 16).ok()?;
    }
    Some(out)
}
