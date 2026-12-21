//! The compositor: keying, mattes, layered layouts and frame-rendered
//! transitions over real media files.
//!
//! The engine here is the one the command line, the JSON-RPC bridge, the
//! render queue and the compositor panel all call, so every path produces
//! the same picture from the same plan. Every picture it draws comes from a
//! decoded video or still image file and every finished output is written
//! atomically, validated against its container format and clean-metadata
//! contract, and published only once validation succeeds.

use std::collections::BTreeMap;
use std::fs::{self, File};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use serde_json::{json, Value};

use crate::audio_mastering::Soundtrack;
use crate::keying::{self, ChromaKeySettings, KeyDistance, LumaKeyRange, LumaKeySettings};
use crate::media_pipeline::aac::{self, AacEncoder};
use crate::media_pipeline::color;
use crate::media_pipeline::compute::ComputeTopology;
use crate::media_pipeline::containers;
use crate::media_pipeline::h264::RealH264Encoder;
use crate::media_pipeline::metadata;
use crate::media_pipeline::mp4::{self, AudioCodec, AudioTrackSpec, Mp4Writer};
use crate::media_pipeline::source::VIDEO_H264;
use crate::media_pipeline::types::{MediaTags, MemoryPolicy};
use crate::scene_transitions;
use crate::studio_compositor::{
    apply_transform, blend_pixel, resize_pixels, BlendMode, Easing, Frame, PixelFormat, Rect, Rgb,
    Transform, Vec2,
};

type R<T> = Result<T, String>;

static TEMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// The names the compositor answers to.
pub const OPERATIONS: &[&'static str] = &[
    "chroma_key",
    "composite",
    "transition",
    "compositor_describe",
    "compositor_widgets",
];

/// The dotted names the compositor answers to as well.
pub use crate::settings_registry::COMPOSITOR_ALIASES as ALIASES;

/// Settings keys injected by the operation runner from `compositor.*` defaults.
const SETTING_KEYS: &[&str] = &[
    "key.color",
    "key.similarity",
    "key.smoothness",
    "key.spill",
    "key.feather",
    "key.choke",
    "key.distance",
    "luma.threshold",
    "luma.softness",
    "luma.range",
    "luma.inverted",
    "matte.inverted",
    "matte.premultiplied",
    "matte.use_luma",
    "layer.opacity",
    "layer.scale",
    "layer.rotation",
    "layer.border_width",
    "layer.shadow_offset_x",
    "layer.shadow_offset_y",
    "layer.shadow_blur",
    "layer.shadow_opacity",
    "blend_mode",
    "layout",
    "transition.kind",
    "transition.direction",
    "transition.duration_ms",
    "transition.easing",
    "transition.softness",
    "transition.iris_open",
];

const CHROMA_KEY_KEYS: &[&str] = &[
    "source",
    "output",
    "width",
    "height",
    "fps",
    "background",
    "background_color",
    "border",
    "shadow",
];

const COMPOSITE_KEYS: &[&str] = &[
    "output",
    "width",
    "height",
    "fps",
    "background",
    "background_color",
    "layout",
    "layers",
];

const TRANSITION_KEYS: &[&str] = &[
    "first",
    "second",
    "output",
    "width",
    "height",
    "fps",
    "kind",
    "direction",
    "duration_ms",
    "easing",
    "softness",
    "iris_open",
];

const WIDGET_KEYS: &[&str] = &[
    "layers",
    "background",
    "first",
    "second",
    "output",
    "width",
    "height",
    "fps",
    "commands",
    "command",
    "arguments",
];

const LAYER_KEYS: &[&str] = &[
    "id",
    "source",
    "position",
    "scale",
    "rotation",
    "crop",
    "opacity",
    "blend",
    "key",
    "matte",
    "border",
    "shadow",
    "visible",
];

const CHROMA_KEY_OBJECT_KEYS: &[&str] = &[
    "type",
    "color",
    "similarity",
    "smoothness",
    "spill",
    "feather",
    "choke",
    "distance",
];

const LUMA_KEY_OBJECT_KEYS: &[&str] = &["type", "threshold", "softness", "range", "inverted"];

const MATTE_OBJECT_KEYS: &[&str] = &["layer", "source", "inverted", "premultiplied", "use_luma"];

const BORDER_OBJECT_KEYS: &[&str] = &["width", "color"];

const SHADOW_OBJECT_KEYS: &[&str] = &["offset_x", "offset_y", "blur", "opacity", "color"];

const WIDGET_LAYER_KEYS: &[&str] = &["id", "source"];

const WIDGET_COMMAND_KEYS: &[&str] = &["command", "arguments"];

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

/// Supported output container formats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OutputContainer {
    Mp4,
    Mov,
    Mkv,
}

impl OutputContainer {
    /// Identify the output container from the destination extension, rejecting
    /// missing or unsupported extensions explicitly.
    pub fn from_path(path: &Path) -> R<Self> {
        let Some(ext) = path.extension().and_then(|e| e.to_str()) else {
            return Err(
                "Output path must specify a supported container extension (.mp4, .mkv, .mov)"
                    .to_string(),
            );
        };
        match ext.to_ascii_lowercase().as_str() {
            "mp4" => Ok(Self::Mp4),
            "mov" => Ok(Self::Mov),
            "mkv" => Ok(Self::Mkv),
            other => Err(format!(
                "Unsupported output container '.{other}': supported extensions are .mp4, .mkv, .mov"
            )),
        }
    }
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
#[derive(Clone, Debug, PartialEq)]
pub struct Defaults {
    pub key_color: [u8; 3],
    pub similarity: f32,
    pub smoothness: f32,
    pub spill: f32,
    pub feather: f32,
    pub choke: f32,
    pub key_distance: KeyDistance,
    pub luma_threshold: f32,
    pub luma_softness: f32,
    pub luma_range: LumaKeyRange,
    pub luma_inverted: bool,
    pub matte_inverted: bool,
    pub matte_premultiplied: bool,
    pub matte_use_luma: bool,
    pub opacity: f32,
    pub scale: f32,
    pub rotation: f32,
    pub border_width: f32,
    pub shadow_offset_x: f32,
    pub shadow_offset_y: f32,
    pub shadow_blur: f32,
    pub shadow_opacity: f32,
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
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub background_color: [u8; 3],
    pub background: Option<String>,
    pub layout: Layout,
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
    pub output: PathBuf,
    pub frames: u32,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    pub audio: Vec<AudioReport>,
}

/// What one sound track of a finished file carries.
#[derive(Clone, Debug, PartialEq)]
pub struct AudioReport {
    pub language: String,
    pub name: String,
    pub codec: String,
}

/// Validate that a JSON value is an object containing only allowed keys.
fn validate_object_keys(value: &Value, context: &str, allowed_groups: &[&[&str]]) -> R<()> {
    let Some(map) = value.as_object() else {
        return Err(format!("{context} must be a JSON object"));
    };
    for key in map.keys() {
        let ok = allowed_groups
            .iter()
            .any(|group| group.iter().any(|allowed| *allowed == key));
        if !ok {
            return Err(format!("Unknown field '{key}' in {context}"));
        }
    }
    Ok(())
}

/// Run one of the compositor operations.
pub fn operation(name: &str, request: &Value) -> R<Value> {
    match name {
        "chroma_key" => chroma_key(request),
        "composite" => composite(request),
        "transition" => transition(request),
        "compositor_describe" => {
            validate_object_keys(request, "compositor_describe request", &[])?;
            Ok(describe())
        }
        "compositor_widgets" => widget(request),
        other => Err(format!("The compositor has no operation called {other}")),
    }
}

/// Run the commands the compositor panel declares.
pub fn widget(request: &Value) -> R<Value> {
    validate_object_keys(
        request,
        "compositor_widgets request",
        &[SETTING_KEYS, WIDGET_KEYS],
    )?;
    let mut surface = crate::dazzle_compositor_widgets::CompositorSurface::new();
    if let Some(raw_layers) = request.get("layers") {
        let Some(layers) = raw_layers.as_array() else {
            return Err("Field 'layers' must be an array".to_string());
        };
        for (index, layer) in layers.iter().enumerate() {
            validate_object_keys(
                layer,
                &format!("compositor_widgets layer {index}"),
                &[WIDGET_LAYER_KEYS],
            )?;
            let id = optional_text(layer, "id")?.unwrap_or_else(|| format!("layer{index}"));
            let source = optional_text(layer, "source")?
                .ok_or_else(|| "The compositor panel names no source for a layer".to_string())?;
            surface.add_layer(&id, &source);
        }
    }
    if let Some(background) = optional_text(request, "background")? {
        surface.set_background(&background);
    }
    if let Some(first) = optional_text(request, "first")? {
        surface.set_first(&first);
    }
    if let Some(second) = optional_text(request, "second")? {
        surface.set_second(&second);
    }
    if let Some(output) = optional_text(request, "output")? {
        surface.set_output_path(&output);
    }
    if request.get("width").is_some() || request.get("height").is_some() {
        let width = optional_u32(request, "width")?.ok_or("Provide both width and height")?;
        let height = optional_u32(request, "height")?.ok_or("Provide both width and height")?;
        validate_canvas_dimensions(width, height)?;
        let fps = optional_u32(request, "fps")?.unwrap_or(25);
        if fps == 0 {
            return Err("Field 'fps' must be at least 1".to_string());
        }
        surface.set_canvas(width, height, fps);
    } else if let Some(fps) = optional_u32(request, "fps")? {
        if fps == 0 {
            return Err("Field 'fps' must be at least 1".to_string());
        }
        surface.set_fps(fps);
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

fn widget_settings(
    request: &Value,
    surface: &mut crate::dazzle_compositor_widgets::CompositorSurface,
) -> R<()> {
    if let Some(colour) = optional_text(request, "key.color")? {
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
        if let Some(value) = optional_number(request, key)? {
            surface.set_field(field, value)?;
        }
    }
    if let Some(layout) = optional_text(request, "layout")? {
        surface.select_layout(&layout)?;
    }
    if let Some(kind) = optional_text(request, "transition.kind")? {
        surface.select_transition(&kind)?;
    }
    if let Some(direction) = optional_text(request, "transition.direction")? {
        surface.select_direction(&direction)?;
    }
    if let Some(easing) = optional_text(request, "transition.easing")? {
        surface.select_easing(&easing)?;
    }
    Ok(())
}

fn widget_commands(request: &Value) -> R<Vec<(String, Option<String>)>> {
    let arguments_of = |value: &Value| -> Option<String> {
        value.get("arguments").map(|arguments| match arguments {
            Value::String(text) => text.clone(),
            other => other.to_string(),
        })
    };
    let mut out = Vec::new();
    if let Some(raw_items) = request.get("commands") {
        let Some(items) = raw_items.as_array() else {
            return Err("Field 'commands' must be an array".to_string());
        };
        for (index, item) in items.iter().enumerate() {
            validate_object_keys(
                item,
                &format!("compositor_widgets command {index}"),
                &[WIDGET_COMMAND_KEYS],
            )?;
            let command = optional_text(item, "command")?
                .ok_or_else(|| "The compositor panel names no command".to_string())?;
            out.push((command, arguments_of(item)));
        }
    }
    if out.is_empty() {
        if let Some(command) = optional_text(request, "command")? {
            out.push((command, arguments_of(request)));
        }
    }
    Ok(out)
}

/// Draw a whole plan into a file.
pub fn render(plan: &CompositePlan, output: &Path) -> R<RenderReport> {
    render_plan(plan, output)
}

/// Read a whole plan out of a request and draw it into a file.
pub fn render_request(request: &Value, output: &Path) -> R<RenderReport> {
    if request.get("first").is_some() || request.get("second").is_some() {
        validate_object_keys(
            request,
            "transition request",
            &[SETTING_KEYS, TRANSITION_KEYS],
        )?;
        let first = optional_text(request, "first")?
            .ok_or_else(|| "The transition names no first clip".to_string())?;
        let second = optional_text(request, "second")?
            .ok_or_else(|| "The transition names no second clip".to_string())?;
        let spec = transition_from(request)?;
        return render_change(&first, &second, &spec, request, output);
    }
    validate_object_keys(
        request,
        "composite request",
        &[SETTING_KEYS, COMPOSITE_KEYS],
    )?;
    let plan = plan_from(request)?;
    render(&plan, output)
}

/// Render a single live preview frame (RGBA8) from a composite or transition request
/// without writing any output file.
pub fn preview_frame(request: &Value) -> R<(u32, u32, Vec<u8>)> {
    if request.get("first").is_some() || request.get("second").is_some() {
        validate_object_keys(
            request,
            "transition preview request",
            &[SETTING_KEYS, TRANSITION_KEYS],
        )?;
        let first = optional_text(request, "first")?
            .ok_or_else(|| "The transition names no first clip".to_string())?;
        let second = optional_text(request, "second")?
            .ok_or_else(|| "The transition names no second clip".to_string())?;
        let spec = transition_from(request)?;
        let left = MediaClip::open(Path::new(&first))?;
        let right = MediaClip::open(Path::new(&second))?;
        let width = optional_u32(request, "width")?.unwrap_or(left.width);
        let height = optional_u32(request, "height")?.unwrap_or(left.height);
        validate_canvas_dimensions(width, height)?;
        let from = fit_canvas(left.picture(0)?, left.width, left.height, width, height)?;
        let to = fit_canvas(right.picture(0)?, right.width, right.height, width, height)?;
        let rgba = blend_transition(&from, &to, width, height, &spec, 0.5)?;
        return Ok((width, height, rgba));
    }
    validate_object_keys(
        request,
        "composite preview request",
        &[SETTING_KEYS, COMPOSITE_KEYS],
    )?;
    let plan = plan_from(request)?;
    let background = match &plan.background {
        Some(path) => Some(MediaClip::open(Path::new(path))?),
        None => None,
    };
    let mut layers = Vec::with_capacity(plan.layers.len());
    for layer in &plan.layers {
        layers.push(MediaClip::open(Path::new(&layer.source))?);
    }
    let mut matte_clips = Vec::new();
    for layer in &plan.layers {
        let Some(matte) = &layer.matte else {
            continue;
        };
        let Some(path) = &matte.source else {
            continue;
        };
        if matte_clips.iter().any(|(name, _): &(String, MediaClip)| name == path) {
            continue;
        }
        matte_clips.push((path.clone(), MediaClip::open(Path::new(path))?));
    }
    let rgba = draw_frame(&plan, 0, background.as_ref(), &layers, &matte_clips)?;
    Ok((plan.width, plan.height, rgba))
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

/// Validate a rendered output file against its container contract and clean-metadata rules.
/// Returns the verified video frame count.
pub fn validate_output_file(path: &Path, expected_frames: Option<usize>) -> R<usize> {
    let container = OutputContainer::from_path(path)?;
    let bytes = fs::read(path)
        .map_err(|error| format!("Cannot read rendered output {}: {error}", path.display()))?;
    if bytes.is_empty() {
        return Err("Rendered output file is empty".to_string());
    }
    metadata::verify_clean_metadata(&bytes)?;
    let frames = match container {
        OutputContainer::Mp4 => {
            if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
                return Err("Rendered MP4 does not start with an ftyp box".to_string());
            }
            if &bytes[8..12] == b"qt  " {
                return Err("Rendered MP4 carries a QuickTime brand instead of MP4".to_string());
            }
            let tracks = mp4::read_tracks(path)?;
            tracks
                .iter()
                .find(|track| track.is_video() && track.codec == "avc1")
                .map(|track| track.sizes.len())
                .unwrap_or(0)
        }
        OutputContainer::Mov => {
            if bytes.len() < 12 || &bytes[4..12] != b"ftypqt  " {
                return Err("Rendered MOV does not carry a QuickTime ftyp header".to_string());
            }
            let tracks = mp4::read_tracks(path)?;
            tracks
                .iter()
                .find(|track| track.is_video() && track.codec == "avc1")
                .map(|track| track.sizes.len())
                .unwrap_or(0)
        }
        OutputContainer::Mkv => {
            if bytes.len() < 4 || &bytes[0..4] != &[0x1A, 0x45, 0xDF, 0xA3] {
                return Err("Rendered MKV does not carry an EBML Matroska header".to_string());
            }
            let info = containers::probe_matroska(path)?;
            if info.size.0 == 0 || info.size.1 == 0 || info.video != VIDEO_H264 {
                return Err("Rendered MKV has no valid H.264 video track".to_string());
            }
            let clip = crate::footage::read_picture_only(path)?;
            clip.frames.len()
        }
    };
    if frames == 0 {
        return Err("Rendered output has no decodable video frames".to_string());
    }
    if let Some(expected) = expected_frames {
        if frames != expected {
            return Err(format!(
                "Rendered output has {frames} video frames, expected {expected}"
            ));
        }
    }
    Ok(frames)
}

/// The description of every parameter the compositor holds.
pub fn describe() -> Value {
    json!({
        "operations": OPERATIONS,
        "output_containers": ["mp4", "mkv", "mov"],
        "input_formats": ["mp4", "mov", "mkv", "vob", "mpg", "ts", "m2v", "avi", "wmv", "png", "ppm", "pgm", "pam", "bmp", "tga"],
        "fields": {
            "source": "the file the job plays",
            "background": "the file the canvas starts as",
            "background_color": "the colour the canvas starts as",
            "output": "the file the job writes (.mp4, .mkv, or .mov)",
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
    validate_object_keys(
        request,
        "chroma_key request",
        &[SETTING_KEYS, CHROMA_KEY_KEYS],
    )?;
    let source = optional_text(request, "source")?
        .ok_or_else(|| "The chroma key names no source".to_string())?;
    let output = optional_text(request, "output")?
        .ok_or_else(|| "The chroma key names no output".to_string())?;
    OutputContainer::from_path(Path::new(&output))?;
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
        validate_object_keys(border, "border", &[BORDER_OBJECT_KEYS])?;
        layer.border = Some(BorderSpec {
            width: number(border, "width", defaults.border_width)? as f32,
            color: colour(border, "color", [255, 255, 255])?,
        });
    }
    if let Some(shadow) = request.get("shadow") {
        validate_object_keys(shadow, "shadow", &[SHADOW_OBJECT_KEYS])?;
        layer.shadow = Some(ShadowSpec {
            offset_x: number(shadow, "offset_x", defaults.shadow_offset_x)? as f32,
            offset_y: number(shadow, "offset_y", defaults.shadow_offset_y)? as f32,
            blur: number(shadow, "blur", defaults.shadow_blur)? as f32,
            opacity: number(shadow, "opacity", defaults.shadow_opacity)? as f32,
            color: colour(shadow, "color", [0, 0, 0])?,
        });
    }
    let fps = optional_u32(request, "fps")?.unwrap_or(25);
    if fps == 0 {
        return Err("Field 'fps' must be at least 1".to_string());
    }
    let background = optional_text(request, "background")?;
    let mut width = optional_u32(request, "width")?.unwrap_or(1280);
    let mut height = optional_u32(request, "height")?.unwrap_or(720);
    if background.is_none() && (request.get("width").is_none() || request.get("height").is_none()) {
        let (src_w, src_h) = source_size(&layer.source)?;
        if request.get("width").is_none() {
            width = ((src_w + 1) & !1).max(16);
        }
        if request.get("height").is_none() {
            height = ((src_h + 1) & !1).max(16);
        }
    }
    validate_canvas_dimensions(width, height)?;
    let plan = CompositePlan {
        width,
        height,
        fps,
        background_color: colour(request, "background_color", [0, 0, 0])?,
        background,
        layout: Layout::Custom,
        layers: vec![layer],
    };
    let report = render_plan(&plan, Path::new(&output))?;
    Ok(report_to_value(&report))
}

/// Render a stack of layers into a file.
fn composite(request: &Value) -> R<Value> {
    validate_object_keys(
        request,
        "composite request",
        &[SETTING_KEYS, COMPOSITE_KEYS],
    )?;
    let output = optional_text(request, "output")?
        .ok_or_else(|| "The composite names no output".to_string())?;
    OutputContainer::from_path(Path::new(&output))?;
    let plan = plan_from(request)?;
    let report = render_plan(&plan, Path::new(&output))?;
    Ok(report_to_value(&report))
}

/// Render a transition between two clips into a file.
fn transition(request: &Value) -> R<Value> {
    validate_object_keys(
        request,
        "transition request",
        &[SETTING_KEYS, TRANSITION_KEYS],
    )?;
    let first = optional_text(request, "first")?
        .ok_or_else(|| "The transition names no first clip".to_string())?;
    let second = optional_text(request, "second")?
        .ok_or_else(|| "The transition names no second clip".to_string())?;
    let output = optional_text(request, "output")?
        .ok_or_else(|| "The transition names no output".to_string())?;
    OutputContainer::from_path(Path::new(&output))?;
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

fn validate_canvas_dimensions(width: u32, height: u32) -> R<()> {
    if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
        return Err(format!(
            "Canvas dimensions {width}x{height} must be even and at least 16x16"
        ));
    }
    Ok(())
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
        Some(_) => return Err("Field 'layers' must be an array".into()),
        None => return Err("The composite holds no layers".into()),
    };
    if layers.is_empty() {
        return Err("The composite holds no layers".into());
    }
    let width = optional_u32(request, "width")?.unwrap_or(1280);
    let height = optional_u32(request, "height")?.unwrap_or(720);
    validate_canvas_dimensions(width, height)?;
    let fps = optional_u32(request, "fps")?.unwrap_or(25);
    if fps == 0 {
        return Err("Field 'fps' must be at least 1".into());
    }
    let mut plan = CompositePlan {
        width,
        height,
        fps,
        background_color: colour(request, "background_color", [0, 0, 0])?,
        background: optional_text(request, "background")?,
        layout: Layout::Custom,
        layers,
    };
    if let Some(name) = optional_text(request, "layout")? {
        plan.layout = match name.as_str() {
            "custom" => Layout::Custom,
            "side_by_side" => Layout::SideBySide,
            "top_bottom" => Layout::TopBottom,
            "grid_2x2" => Layout::Grid2x2,
            other => return Err(format!("There is no layout called {other}")),
        };
    }
    Ok(plan)
}

/// The values a plan falls back on, read out of the request.
fn defaults_from(request: &Value) -> R<Defaults> {
    let mut defaults = Defaults::default();
    if let Some(value) = request.get("key.color") {
        defaults.key_color = parse_colour_value(value, "key.color")?;
    }
    defaults.similarity = number(request, "key.similarity", defaults.similarity as f64)? as f32;
    defaults.smoothness = number(request, "key.smoothness", defaults.smoothness as f64)? as f32;
    defaults.spill = number(request, "key.spill", defaults.spill as f64)? as f32;
    defaults.feather = number(request, "key.feather", defaults.feather as f64)? as f32;
    defaults.choke = number(request, "key.choke", defaults.choke as f64)? as f32;
    if let Some(name) = optional_text(request, "key.distance")? {
        defaults.key_distance = match name.as_str() {
            "chebyshev" => KeyDistance::Chebyshev,
            "chroma" => KeyDistance::Chroma,
            other => return Err(format!("There is no key distance called {other}")),
        };
    }
    defaults.luma_threshold =
        number(request, "luma.threshold", defaults.luma_threshold as f64)? as f32;
    defaults.luma_softness = number(request, "luma.softness", defaults.luma_softness as f64)? as f32;
    if let Some(name) = optional_text(request, "luma.range")? {
        defaults.luma_range = match name.as_str() {
            "bright" => LumaKeyRange::Bright,
            "dark" => LumaKeyRange::Dark,
            other => return Err(format!("There is no luma range called {other}")),
        };
    }
    defaults.luma_inverted = flag(request, "luma.inverted")?;
    defaults.matte_inverted = flag(request, "matte.inverted")?;
    defaults.matte_premultiplied = flag(request, "matte.premultiplied")?;
    defaults.matte_use_luma = flag(request, "matte.use_luma")?;
    defaults.opacity = number(request, "layer.opacity", defaults.opacity as f64)? as f32;
    defaults.scale = number(request, "layer.scale", defaults.scale as f64)? as f32;
    defaults.rotation = number(request, "layer.rotation", defaults.rotation as f64)? as f32;
    defaults.border_width = number(request, "layer.border_width", defaults.border_width as f64)? as f32;
    defaults.shadow_offset_x =
        number(request, "layer.shadow_offset_x", defaults.shadow_offset_x as f64)? as f32;
    defaults.shadow_offset_y =
        number(request, "layer.shadow_offset_y", defaults.shadow_offset_y as f64)? as f32;
    defaults.shadow_blur = number(request, "layer.shadow_blur", defaults.shadow_blur as f64)? as f32;
    defaults.shadow_opacity =
        number(request, "layer.shadow_opacity", defaults.shadow_opacity as f64)? as f32;
    if let Some(name) = optional_text(request, "blend_mode")? {
        defaults.blend = BlendMode::parse(&name)
            .ok_or_else(|| format!("There is no blend mode called {name}"))?;
    }
    Ok(defaults)
}

/// Read one layer out of a request.
fn layer_from(value: &Value, index: usize, defaults: &Defaults) -> R<LayerSpec> {
    validate_object_keys(value, &format!("layer {index}"), &[LAYER_KEYS])?;
    let source = optional_text(value, "source")?
        .ok_or_else(|| format!("The layer at {index} names no source"))?;
    let mut layer = LayerSpec {
        id: optional_text(value, "id")?.unwrap_or_else(|| format!("layer{index}")),
        source,
        scale: [defaults.scale, defaults.scale],
        rotation: defaults.rotation,
        opacity: defaults.opacity,
        blend: defaults.blend,
        ..LayerSpec::default()
    };
    if let Some(raw_pos) = value.get("position") {
        let Some(position) = raw_pos.as_array() else {
            return Err("Field 'position' must be a two-element array".into());
        };
        if position.len() != 2 {
            return Err("Field 'position' must contain exactly two numbers".into());
        }
        layer.position = [
            finite_f32(&position[0], "position[0]")?,
            finite_f32(&position[1], "position[1]")?,
        ];
    }
    if let Some(raw_scale) = value.get("scale") {
        let Some(scale) = raw_scale.as_array() else {
            return Err("Field 'scale' must be a two-element array".into());
        };
        if scale.len() != 2 {
            return Err("Field 'scale' must contain exactly two numbers".into());
        }
        let sx = finite_f32(&scale[0], "scale[0]")?;
        let sy = finite_f32(&scale[1], "scale[1]")?;
        if sx <= 0.0 || sy <= 0.0 {
            return Err("Field 'scale' entries must be positive".into());
        }
        layer.scale = [sx, sy];
    }
    layer.rotation = number(value, "rotation", layer.rotation as f64)? as f32;
    layer.opacity = number(value, "opacity", layer.opacity as f64)? as f32;
    if !(0.0..=1.0).contains(&layer.opacity) {
        return Err("Field 'opacity' must be between 0 and 1".into());
    }
    if let Some(name) = optional_text(value, "blend")? {
        layer.blend = BlendMode::parse(&name)
            .ok_or_else(|| format!("There is no blend mode called {name}"))?;
    }
    if let Some(raw_crop) = value.get("crop") {
        let Some(crop) = raw_crop.as_array() else {
            return Err("Field 'crop' must be a four-element array".into());
        };
        if crop.len() != 4 {
            return Err("Field 'crop' must contain exactly four numbers".into());
        }
        layer.crop = Some([
            finite_f32(&crop[0], "crop[0]")?,
            finite_f32(&crop[1], "crop[1]")?,
            finite_f32(&crop[2], "crop[2]")?,
            finite_f32(&crop[3], "crop[3]")?,
        ]);
    }
    if let Some(key) = value.get("key") {
        layer.key = Some(key_from(key, defaults)?);
    }
    if let Some(matte) = value.get("matte") {
        validate_object_keys(matte, "matte", &[MATTE_OBJECT_KEYS])?;
        layer.matte = Some(MatteSpec {
            layer: optional_text(matte, "layer")?,
            source: optional_text(matte, "source")?,
            inverted: flag(matte, "inverted")? || defaults.matte_inverted,
            premultiplied: flag(matte, "premultiplied")? || defaults.matte_premultiplied,
            use_luma: flag(matte, "use_luma")? || defaults.matte_use_luma,
        });
    }
    if let Some(border) = value.get("border") {
        validate_object_keys(border, "border", &[BORDER_OBJECT_KEYS])?;
        layer.border = Some(BorderSpec {
            width: number(border, "width", defaults.border_width)? as f32,
            color: colour(border, "color", [255, 255, 255])?,
        });
    }
    if let Some(shadow) = value.get("shadow") {
        validate_object_keys(shadow, "shadow", &[SHADOW_OBJECT_KEYS])?;
        layer.shadow = Some(ShadowSpec {
            offset_x: number(shadow, "offset_x", defaults.shadow_offset_x)? as f32,
            offset_y: number(shadow, "offset_y", defaults.shadow_offset_y)? as f32,
            blur: number(shadow, "blur", defaults.shadow_blur)? as f32,
            opacity: number(shadow, "opacity", defaults.shadow_opacity)? as f32,
            color: colour(shadow, "color", [0, 0, 0])?,
        });
    }
    if let Some(raw_visible) = value.get("visible") {
        layer.visible = raw_visible
            .as_bool()
            .ok_or_else(|| "Field 'visible' must be a boolean".to_string())?;
    }
    Ok(layer)
}

/// Read a key out of a request.
fn key_from(value: &Value, defaults: &Defaults) -> R<KeySpec> {
    if !value.is_object() {
        return Err("Field 'key' must be a JSON object".into());
    }
    let kind = optional_text(value, "type")?.unwrap_or_else(|| "chroma".to_string());
    match kind.as_str() {
        "chroma" => {
            validate_object_keys(value, "chroma key", &[CHROMA_KEY_OBJECT_KEYS])?;
            let color = match value.get("color") {
                Some(raw) => parse_colour_value(raw, "key.color")?,
                None => defaults.key_color,
            };
            let similarity = number(value, "similarity", defaults.similarity as f64)? as f32;
            let smoothness = number(value, "smoothness", defaults.smoothness as f64)? as f32;
            let distance = match optional_text(value, "distance")?.as_deref() {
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
            settings.spill = number(value, "spill", defaults.spill as f64)? as f32;
            settings.feather = number(value, "feather", defaults.feather as f64)? as f32;
            settings.choke = number(value, "choke", defaults.choke as f64)? as f32;
            Ok(KeySpec::Chroma(settings))
        }
        "luma" => {
            validate_object_keys(value, "luma key", &[LUMA_KEY_OBJECT_KEYS])?;
            Ok(KeySpec::Luma(LumaKeySettings {
                threshold: number(value, "threshold", defaults.luma_threshold as f64)? as f32,
                softness: number(value, "softness", defaults.luma_softness as f64)? as f32,
                range: match optional_text(value, "range")?.as_deref() {
                    Some("bright") => LumaKeyRange::Bright,
                    Some("dark") | None => defaults.luma_range,
                    Some(other) => return Err(format!("There is no luma range called {other}")),
                },
                inverted: flag(value, "inverted")? || defaults.luma_inverted,
            }))
        }
        other => Err(format!("There is no key called {other}")),
    }
}

/// Read a transition out of a request.
fn transition_from(request: &Value) -> R<TransitionSpec> {
    let mut spec = TransitionSpec::default();
    let kind = optional_text(request, "transition.kind")?
        .or(optional_text(request, "kind")?)
        .unwrap_or_else(|| "cross_dissolve".to_string());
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
    if let Some(name) = optional_text(request, "transition.direction")?
        .or(optional_text(request, "direction")?)
    {
        spec.direction = TransitionDirection::parse(&name)
            .ok_or_else(|| format!("There is no direction called {name}"))?;
    }
    let duration = optional_number(request, "transition.duration_ms")?
        .or(optional_number(request, "duration_ms")?)
        .unwrap_or(f64::from(spec.duration_ms));
    if duration <= 0.0 || duration > f64::from(u32::MAX) {
        return Err("Transition duration_ms must be positive".to_string());
    }
    spec.duration_ms = duration.round() as u32;
    if let Some(name) = optional_text(request, "transition.easing")?
        .or(optional_text(request, "easing")?)
    {
        spec.easing = Easing::parse(&name)
            .ok_or_else(|| format!("There is no easing called {name}"))?;
    }
    let softness = optional_number(request, "transition.softness")?
        .or(optional_number(request, "softness")?)
        .unwrap_or(f64::from(spec.softness));
    if !(0.0..=1.0).contains(&softness) {
        return Err("Transition softness must be between 0 and 1".to_string());
    }
    spec.softness = softness as f32;
    if let Some(open) = optional_flag(request, "transition.iris_open")?
        .or(optional_flag(request, "iris_open")?)
    {
        spec.iris_open = open;
    }
    Ok(spec)
}

/// The size of the picture a file holds (supports video containers and still images).
fn source_size(path: &str) -> R<(u32, u32)> {
    let p = Path::new(path);
    if let Some((w, h, _)) = still_image::decode(p)? {
        return Ok((w, h));
    }
    if let Ok(tracks) = mp4::read_tracks(p) {
        if let Some(video) = tracks.iter().find(|track| track.is_video()) {
            if video.width > 0 && video.height > 0 {
                return Ok((video.width, video.height));
            }
        }
    }
    let clip = crate::footage::read_picture_only(p)?;
    if clip.width == 0 || clip.height == 0 {
        return Err(format!("The file {path} holds no picture"));
    }
    Ok((clip.width as u32, clip.height as u32))
}

/// A decoded video clip or still image ready for compositing.
struct MediaClip {
    width: u32,
    height: u32,
    frames: Vec<Vec<u8>>,
    is_still: bool,
}

impl MediaClip {
    /// Open any supported video file (MP4, MOV, MKV, VOB/MPEG-2, TS, M2V, AVI, WMV, etc.)
    /// or still image (PNG, PPM, PGM, PAM, BMP, TGA) using the studio decode pipeline.
    fn open(path: &Path) -> R<Self> {
        if !path.is_file() {
            return Err(format!("Source file does not exist: {}", path.display()));
        }
        if let Some((width, height, rgba)) = still_image::decode(path)? {
            return Ok(Self {
                width,
                height,
                frames: vec![rgba],
                is_still: true,
            });
        }
        let clip = crate::footage::read_picture_only(path)?;
        if clip.frames.is_empty() || clip.width == 0 || clip.height == 0 {
            return Err(format!("The file {} holds no decodable pictures", path.display()));
        }
        let mut frames = Vec::with_capacity(clip.frames.len());
        for rgb in clip.frames {
            let mut rgba = Vec::with_capacity(rgb.len() / 3 * 4);
            for pixel in rgb.chunks_exact(3) {
                rgba.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
            }
            frames.push(rgba);
        }
        Ok(Self {
            width: clip.width as u32,
            height: clip.height as u32,
            frames,
            is_still: false,
        })
    }

    fn frames(&self) -> usize {
        self.frames.len()
    }

    fn picture(&self, index: usize) -> R<&[u8]> {
        if self.frames.is_empty() {
            return Err("The file holds no pictures".into());
        }
        let wanted = index.min(self.frames.len() - 1);
        Ok(&self.frames[wanted])
    }
}

/// RAII guard for a temporary output file that removes it on any early error or panic.
struct TempFileGuard {
    path: PathBuf,
    armed: bool,
}

impl TempFileGuard {
    fn create_beside(output: &Path) -> R<Self> {
        if let Some(parent) = output.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|error| {
                    format!(
                        "Cannot create output directory {}: {error}",
                        parent.display()
                    )
                })?;
            }
        }
        let seq = TEMP_SEQ.fetch_add(1, Ordering::SeqCst);
        let stem = output
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("compositor-out");
        let ext = output
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("mp4");
        let tmp_name = format!(".{stem}.compositor-tmp-{}-{seq}.{ext}", std::process::id());
        let path = output.with_file_name(tmp_name);
        Ok(Self { path, armed: true })
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn commit(mut self, destination: &Path) -> R<()> {
        fs::rename(&self.path, destination).map_err(|error| {
            format!(
                "Cannot publish output {}: {error}",
                destination.display()
            )
        })?;
        self.armed = false;
        Ok(())
    }
}

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Encoded, metadata-clean audio track ready to write into MP4, MOV, or MKV.
struct EncodedAudioTrack {
    spec: AudioTrackSpec,
    samples: Vec<(Vec<u8>, u32)>,
    media_start: u64,
    lead_ms: u64,
}

impl EncodedAudioTrack {
    fn report(&self) -> AudioReport {
        AudioReport {
            language: String::from_utf8_lossy(&self.spec.language_iso639_2).into_owned(),
            name: self.spec.name.clone(),
            codec: match self.spec.codec {
                AudioCodec::Ac3 => "ac-3".to_string(),
                AudioCodec::Aac { .. } => "aac".to_string(),
            },
        }
    }
}

fn contains_forbidden_bytes(bytes: &[u8]) -> bool {
    metadata::FORBIDDEN_STRINGS
        .iter()
        .any(|needle| bytes.windows(needle.len()).any(|window| window == *needle))
}

fn clean_track_name(name: &str) -> String {
    if metadata::looks_like_provenance(name) {
        return "Sound".to_string();
    }
    let sanitized = metadata::sanitize_text(name);
    if sanitized.is_empty() {
        "Sound".to_string()
    } else {
        sanitized
    }
}

fn encode_soundtrack_aac(sound: &Soundtrack, lead_ms: u64) -> R<EncodedAudioTrack> {
    if !matches!(sound.channels, 1 | 2 | 6) || sound.sample_rate == 0 {
        return Err(format!(
            "Unsupported soundtrack format: {} Hz, {} channels",
            sound.sample_rate, sound.channels
        ));
    }
    let rate = if matches!(
        sound.sample_rate,
        32_000 | 44_100 | 48_000 | 64_000 | 88_200 | 96_000
    ) {
        sound.sample_rate
    } else {
        48_000
    };
    let mut pcm: Vec<i16> = sound
        .samples
        .iter()
        .map(|sample| (sample.clamp(-1.0, 1.0) * 32767.0).round() as i16)
        .collect();
    if rate != sound.sample_rate {
        pcm = aac::resample_pcm_i16(&pcm, sound.channels, sound.sample_rate, rate);
    }
    let frame_len = 1024 * sound.channels;
    if pcm.is_empty() {
        pcm.resize(frame_len, 0);
    } else if pcm.len() % frame_len != 0 {
        pcm.resize(pcm.len().div_ceil(frame_len) * frame_len, 0);
    }
    let enc = AacEncoder::new(rate, sound.channels as u16, 128);
    let encoded = enc.encode_pcm(&pcm, 0);
    let samples = encoded
        .into_iter()
        .map(|s| (s.data, s.samples_per_channel))
        .collect();
    let spec = AudioTrackSpec::aac(
        clean_track_name(&sound.name),
        sound.language,
        enc.sample_rate,
        enc.channels,
        enc.audio_specific_config(),
    );
    Ok(EncodedAudioTrack {
        spec,
        samples,
        media_start: 0,
        lead_ms,
    })
}

fn extract_mp4_audio_tracks(path: &Path) -> R<Option<Vec<EncodedAudioTrack>>> {
    let Ok(tracks) = mp4::read_tracks(path) else {
        return Ok(None);
    };
    let mut sounds: Vec<_> = tracks.iter().filter(|track| !track.is_video()).collect();
    if sounds.is_empty() {
        return Ok(Some(Vec::new()));
    }
    sounds.sort_by_key(|track| {
        let english = track.language.eq_ignore_ascii_case(b"eng");
        match (english, track.enabled) {
            (true, true) => 0,
            (true, false) => 1,
            (false, true) => 2,
            (false, false) => 3,
        }
    });
    let mut file = File::open(path)
        .map_err(|error| format!("Cannot read the file {}: {error}", path.display()))?;
    let mut out = Vec::with_capacity(sounds.len());
    for track in sounds {
        let mut raw_samples = Vec::with_capacity(track.sizes.len());
        let default_spf = samples_per_channel(track);
        for index in 0..track.sizes.len() {
            let sample = mp4::read_sample(&mut file, track, index)?;
            let dur = track
                .sample_durations
                .get(index)
                .copied()
                .filter(|d| *d > 0)
                .unwrap_or(default_spf);
            raw_samples.push((sample, dur));
        }
        if track.is_ac3 {
            let clean_ok = raw_samples
                .iter()
                .all(|(bytes, _)| !contains_forbidden_bytes(bytes));
            if clean_ok {
                let spec = AudioTrackSpec::ac3(
                    clean_track_name(&track.name),
                    track.language,
                    track.sample_rate,
                    track.channels,
                );
                out.push(EncodedAudioTrack {
                    spec,
                    samples: raw_samples,
                    media_start: 0,
                    lead_ms: 0,
                });
            } else {
                let mut ac3_bytes = Vec::new();
                for (bytes, _) in &raw_samples {
                    ac3_bytes.extend_from_slice(bytes);
                }
                let pcm = crate::media_pipeline::ac3::decode_pcm(&ac3_bytes)?;
                let frames = pcm.planes.first().map_or(0, Vec::len);
                let mut interleaved = Vec::with_capacity(frames * pcm.channels);
                for i in 0..frames {
                    for plane in &pcm.planes {
                        interleaved.push(f32::from(plane[i]) / 32768.0);
                    }
                }
                let mut sound = Soundtrack::new(pcm.sample_rate, pcm.channels, interleaved);
                sound.language = track.language;
                sound.name = clean_track_name(&track.name);
                out.push(encode_soundtrack_aac(&sound, 0)?);
            }
        } else if track.codec == "mp4a" {
            let mut cleaned = Vec::with_capacity(raw_samples.len());
            let mut lossless_ok = true;
            for (mut bytes, dur) in raw_samples.clone() {
                if mp4::clean_aac_sample(&mut bytes).is_err() || contains_forbidden_bytes(&bytes) {
                    lossless_ok = false;
                    break;
                }
                cleaned.push((bytes, dur));
            }
            if lossless_ok {
                let spec = AudioTrackSpec::aac(
                    clean_track_name(&track.name),
                    track.language,
                    track.sample_rate,
                    track.channels,
                    track.audio_specific_config,
                );
                out.push(EncodedAudioTrack {
                    spec,
                    samples: cleaned,
                    media_start: track.media_start,
                    lead_ms: 0,
                });
            } else {
                // Re-encode through the clean built-in AAC encoder so no external
                // tool signature or fill payload can survive into the output.
                let raw_only: Vec<Vec<u8>> = raw_samples.into_iter().map(|(b, _)| b).collect();
                let pcm = crate::media_pipeline::decode_audio(
                    &raw_only,
                    usize::from(track.channels.max(1)),
                )?;
                let mut sound = Soundtrack::new(
                    track.sample_rate.max(48_000),
                    usize::from(track.channels.max(1)),
                    pcm,
                );
                sound.language = track.language;
                sound.name = clean_track_name(&track.name);
                out.push(encode_soundtrack_aac(&sound, 0)?);
            }
        }
    }
    Ok(Some(out))
}

fn extract_source_audio(path: &Path) -> R<Vec<EncodedAudioTrack>> {
    if still_image::is_still_image(path)? {
        return Ok(Vec::new());
    }
    if let Some(mp4_tracks) = extract_mp4_audio_tracks(path)? {
        return Ok(mp4_tracks);
    }
    let clip = crate::footage::read(path)?;
    let mut out = Vec::with_capacity(clip.audio.len());
    for sound in &clip.audio {
        out.push(encode_soundtrack_aac(sound, 0)?);
    }
    Ok(out)
}

fn extract_plan_audio(plan: &CompositePlan) -> R<Vec<EncodedAudioTrack>> {
    for layer in plan.layers.iter().filter(|l| l.visible) {
        let tracks = extract_source_audio(Path::new(&layer.source))?;
        if !tracks.is_empty() {
            return Ok(tracks);
        }
    }
    if let Some(bg) = &plan.background {
        return extract_source_audio(Path::new(bg));
    }
    Ok(Vec::new())
}

fn splice_soundtracks(
    first: &Soundtrack,
    second: &Soundtrack,
    transition_frames: usize,
    fps: u32,
) -> R<Soundtrack> {
    let rate = first.sample_rate;
    let channels = first.channels;
    let mut second_samples = second.samples.clone();
    if second.sample_rate != rate || second.channels != channels {
        let pcm_i16: Vec<i16> = second_samples
            .iter()
            .map(|s| (s.clamp(-1.0, 1.0) * 32767.0).round() as i16)
            .collect();
        let resampled = if second.sample_rate != rate {
            aac::resample_pcm_i16(&pcm_i16, second.channels, second.sample_rate, rate)
        } else {
            pcm_i16
        };
        let frames = resampled.len() / second.channels.max(1);
        second_samples = Vec::with_capacity(frames * channels);
        for f in 0..frames {
            for ch in 0..channels {
                let src_ch = ch.min(second.channels.saturating_sub(1));
                second_samples.push(f32::from(resampled[f * second.channels + src_ch]) / 32768.0);
            }
        }
    }
    let skip_frames = if fps > 0 {
        ((transition_frames as u64) * u64::from(rate) / u64::from(fps)) as usize
    } else {
        0
    };
    let skip_samples = skip_frames.saturating_mul(channels).min(second_samples.len());
    let mut merged = first.samples.clone();
    merged.extend_from_slice(&second_samples[skip_samples..]);
    let mut sound = Soundtrack::new(rate, channels, merged);
    sound.language = first.language;
    sound.name = clean_track_name(&first.name);
    Ok(sound)
}

fn extract_transition_audio(
    first: &str,
    second: &str,
    transition_frames: usize,
    fps: u32,
) -> R<Vec<EncodedAudioTrack>> {
    let first_tracks = extract_source_audio(Path::new(first))?;
    let second_tracks = extract_source_audio(Path::new(second))?;
    if first_tracks.is_empty() && second_tracks.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::new();
    let mut second_used = vec![false; second_tracks.len()];
    let mut decoded_first_opt: Option<Vec<Soundtrack>> = None;
    let mut decoded_second_opt: Option<Vec<Soundtrack>> = None;

    for first_track in &first_tracks {
        if let Some(pos) = second_tracks.iter().enumerate().position(|(idx, other)| {
            !second_used[idx]
                && other.spec.language_iso639_2 == first_track.spec.language_iso639_2
        }) {
            second_used[pos] = true;
            let second_track = &second_tracks[pos];
            let compatible_raw = first_track.spec.sample_rate == second_track.spec.sample_rate
                && first_track.spec.channels == second_track.spec.channels
                && matches!(
                    (&first_track.spec.codec, &second_track.spec.codec),
                    (
                        AudioCodec::Aac { audio_specific_config: a },
                        AudioCodec::Aac { audio_specific_config: b }
                    ) if a == b
                );
            if compatible_raw {
                let spf = first_track
                    .samples
                    .first()
                    .map(|(_, d)| *d)
                    .unwrap_or(1024)
                    .max(1);
                let skip_packets = if fps > 0 {
                    ((transition_frames as u64) * u64::from(first_track.spec.sample_rate)
                        / (u64::from(fps) * u64::from(spf))) as usize
                } else {
                    0
                };
                let mut samples = first_track.samples.clone();
                if skip_packets < second_track.samples.len() {
                    samples.extend_from_slice(&second_track.samples[skip_packets..]);
                }
                out.push(EncodedAudioTrack {
                    spec: first_track.spec.clone(),
                    samples,
                    media_start: first_track.media_start,
                    lead_ms: 0,
                });
            } else {
                if decoded_first_opt.is_none() {
                    decoded_first_opt = Some(crate::footage::read(Path::new(first))?.audio);
                }
                if decoded_second_opt.is_none() {
                    decoded_second_opt = Some(crate::footage::read(Path::new(second))?.audio);
                }
                let lang = first_track.spec.language_iso639_2;
                let a = decoded_first_opt
                    .as_ref()
                    .and_then(|v| v.iter().find(|s| s.language == lang));
                let b = decoded_second_opt
                    .as_ref()
                    .and_then(|v| v.iter().find(|s| s.language == lang));
                if let (Some(a), Some(b)) = (a, b) {
                    let spliced = splice_soundtracks(a, b, transition_frames, fps)?;
                    out.push(encode_soundtrack_aac(&spliced, 0)?);
                } else {
                    out.push(EncodedAudioTrack {
                        spec: first_track.spec.clone(),
                        samples: first_track.samples.clone(),
                        media_start: first_track.media_start,
                        lead_ms: 0,
                    });
                }
            }
        } else {
            out.push(EncodedAudioTrack {
                spec: first_track.spec.clone(),
                samples: first_track.samples.clone(),
                media_start: first_track.media_start,
                lead_ms: 0,
            });
        }
    }
    for (pos, track) in second_tracks.iter().enumerate() {
        if second_used[pos] {
            continue;
        }
        let spf = track.samples.first().map(|(_, d)| *d).unwrap_or(1024).max(1);
        let skip_packets = if fps > 0 {
            ((transition_frames as u64) * u64::from(track.spec.sample_rate)
                / (u64::from(fps) * u64::from(spf))) as usize
        } else {
            0
        };
        let samples = if skip_packets < track.samples.len() {
            track.samples[skip_packets..].to_vec()
        } else {
            Vec::new()
        };
        if !samples.is_empty() {
            out.push(EncodedAudioTrack {
                spec: track.spec.clone(),
                samples,
                media_start: track.media_start,
                lead_ms: lead_ms(transition_frames, fps),
            });
        }
    }
    Ok(out)
}

/// Write encoded H.264 video frames + clean audio tracks atomically to the requested container,
/// validate the resulting file before renaming, and publish atomically.
fn write_container_atomic(
    output: &Path,
    width: u32,
    height: u32,
    fps: u32,
    avcc_record: &[u8],
    video_samples: &[(Vec<u8>, bool)],
    audio_tracks: &[EncodedAudioTrack],
) -> R<Vec<AudioReport>> {
    let container = OutputContainer::from_path(output)?;
    validate_canvas_dimensions(width, height)?;
    if video_samples.is_empty() {
        return Err("Cannot write an output file with zero video frames".to_string());
    }
    let guard = TempFileGuard::create_beside(output)?;
    match container {
        OutputContainer::Mp4 | OutputContainer::Mov => {
            let mut writer =
                Mp4Writer::create(guard.path(), width, height, fps, &MediaTags::default(), &[])?;
            if container == OutputContainer::Mov {
                writer.set_quicktime();
            }
            writer.set_video_config(avcc_record.to_vec());
            for (sample, keyframe) in video_samples {
                writer.write_video_sample(sample, *keyframe)?;
            }
            for track in audio_tracks {
                let index = writer.add_audio(track.spec.clone());
                if track.lead_ms > 0 {
                    writer.set_audio_lead_ms(index, track.lead_ms);
                }
                if track.media_start > 0 {
                    writer.set_audio_media_start(index, track.media_start)?;
                }
                let default_dur = track.samples.first().map(|(_, d)| *d).unwrap_or(1024).max(1);
                writer.set_audio_frame_samples(index, default_dur);
                for (sample, dur) in &track.samples {
                    writer.write_audio_sample_with_duration(index, sample, (*dur).max(1))?;
                }
            }
            writer.finish()?;
        }
        OutputContainer::Mkv => {
            matroska::write_mkv(
                guard.path(),
                width,
                height,
                fps,
                avcc_record,
                video_samples,
                audio_tracks,
            )?;
        }
    }
    validate_output_file(guard.path(), Some(video_samples.len()))?;
    guard.commit(output)?;
    Ok(audio_tracks.iter().map(EncodedAudioTrack::report).collect())
}

/// Draw a whole plan into a file.
fn render_plan(plan: &CompositePlan, output: &Path) -> R<RenderReport> {
    OutputContainer::from_path(output)?;
    validate_canvas_dimensions(plan.width, plan.height)?;
    let background: Option<MediaClip> = match &plan.background {
        Some(path) => Some(MediaClip::open(Path::new(path))?),
        None => None,
    };
    let mut layers: Vec<MediaClip> = Vec::with_capacity(plan.layers.len());
    for layer in &plan.layers {
        layers.push(MediaClip::open(Path::new(&layer.source))?);
    }
    let mut matte_clips: Vec<(String, MediaClip)> = Vec::new();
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
        matte_clips.push((path.clone(), MediaClip::open(Path::new(path))?));
    }
    let frames = frame_count(plan, background.as_ref(), &layers);
    let mut encoder = RealH264Encoder::new(
        plan.width as usize,
        plan.height as usize,
        plan.fps,
        4_000,
    );
    let avcc = encoder.avcc_record();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut video_samples = Vec::with_capacity(frames);
    for index in 0..frames {
        let canvas = draw_frame(
            plan,
            index,
            background.as_ref(),
            &layers,
            &matte_clips,
        )?;
        let (y, u, v) = color::rgb24_to_yuv420p(
            &packed_colour(&canvas),
            plan.width as usize,
            plan.height as usize,
        )?;
        let pts_us = (index as u64) * 1_000_000 / u64::from(plan.fps.max(1));
        let keyframe = index % 15 == 0;
        let (frame, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        video_samples.push((frame.avcc_sample, frame.keyframe));
    }
    let audio_tracks = extract_plan_audio(plan)?;
    let audio = write_container_atomic(
        output,
        plan.width,
        plan.height,
        plan.fps,
        &avcc,
        &video_samples,
        &audio_tracks,
    )?;
    Ok(RenderReport {
        output: output.to_path_buf(),
        frames: video_samples.len() as u32,
        width: plan.width,
        height: plan.height,
        fps: plan.fps,
        audio,
    })
}

/// The number of pictures the finished file holds.
fn frame_count(plan: &CompositePlan, background: Option<&MediaClip>, layers: &[MediaClip]) -> usize {
    if let Some(clip) = background {
        if !clip.is_still {
            return clip.frames();
        }
    }
    for (index, layer) in plan.layers.iter().enumerate() {
        if layer.visible && !layers[index].is_still {
            return layers[index].frames();
        }
    }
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
    background: Option<&MediaClip>,
    layers: &[MediaClip],
    matte_clips: &[(String, MediaClip)],
) -> R<Vec<u8>> {
    let mut canvas = vec![0u8; (plan.width as usize) * (plan.height as usize) * 4];
    if let Some(clip) = background {
        let pixels = clip.picture(index)?;
        let scaled = scale_picture(pixels, clip.width, clip.height, plan.width, plan.height)?;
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
    let mut mattes: BTreeMap<String, Vec<u8>> = BTreeMap::new();
    for (path, clip) in matte_clips {
        let pixels = clip.picture(index)?;
        let has_alpha = pixels.chunks_exact(4).any(|p| p[3] != 255);
        let plane = matte_plane(pixels, clip.width, clip.height, has_alpha);
        mattes.insert(path.clone(), plane);
    }
    let mut pictures: Vec<Option<(u32, u32, Vec<u8>)>> = Vec::with_capacity(plan.layers.len());
    for (position, layer) in plan.layers.iter().enumerate() {
        if !layer.visible {
            pictures.push(None);
            continue;
        }
        let clip = &layers[position];
        pictures.push(Some((clip.width, clip.height, clip.picture(index)?.to_vec())));
    }
    for (position, layer) in plan.layers.iter().enumerate() {
        let Some((width, height, pixels)) = pictures[position].clone() else {
            continue;
        };
        if matte_names_are_used(&plan.layers, &layer.id) {
            let mut working = pixels;
            let keyed = layer.key.is_some() || working.chunks_exact(4).any(|p| p[3] != 255);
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

fn matte_names_are_used(layers: &[LayerSpec], id: &str) -> bool {
    layers.iter().any(|layer| {
        layer
            .matte
            .as_ref()
            .map(|matte| matte.layer.as_deref() == Some(id))
            .unwrap_or(false)
    })
}

fn matte_plane(pixels: &[u8], width: u32, height: u32, use_alpha: bool) -> Vec<u8> {
    let mut plane = Vec::with_capacity((width as usize) * (height as usize));
    for pixel in pixels.chunks_exact(4) {
        plane.push(if use_alpha {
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

fn apply_layer_key(pixels: &mut [u8], width: u32, height: u32, key: Option<&KeySpec>) {
    match key {
        Some(KeySpec::Chroma(settings)) => keying::key_chroma(pixels, width, height, settings),
        Some(KeySpec::Luma(settings)) => keying::key_luma(pixels, settings),
        None => {}
    }
}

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

fn scale_picture(
    pixels: &[u8],
    width: u32,
    height: u32,
    to_width: u32,
    to_height: u32,
) -> R<Vec<u8>> {
    resize_pixels(pixels, width, height, to_width, to_height)
}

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

/// Draw a transition between two clips into a file.
fn render_transition(
    first: &str,
    second: &str,
    spec: &TransitionSpec,
    request: &Value,
    output: &Path,
) -> R<RenderReport> {
    OutputContainer::from_path(output)?;
    let left = MediaClip::open(Path::new(first))?;
    let right = MediaClip::open(Path::new(second))?;
    let width = optional_u32(request, "width")?.unwrap_or(((left.width + 1) & !1).max(16));
    let height = optional_u32(request, "height")?.unwrap_or(((left.height + 1) & !1).max(16));
    validate_canvas_dimensions(width, height)?;
    let fps = optional_u32(request, "fps")?.unwrap_or(25);
    if fps == 0 {
        return Err("Field 'fps' must be at least 1".to_string());
    }
    let left_frames = left.frames();
    let right_frames = right.frames();
    let transition_frames = ((u64::from(spec.duration_ms) * u64::from(fps)) / 1000).max(1) as usize;
    let transition_frames = transition_frames.min(left_frames.max(1)).min(right_frames.max(1));
    let total = left_frames + right_frames - transition_frames;
    let mut encoder = RealH264Encoder::new(width as usize, height as usize, fps, 4_000);
    let avcc = encoder.avcc_record();
    let topology = ComputeTopology::discover(MemoryPolicy::Standard, false);
    let mut video_samples = Vec::with_capacity(total);
    for index in 0..total {
        let canvas = if index < left_frames - transition_frames {
            let pixels = left.picture(index)?;
            fit_canvas(pixels, left.width, left.height, width, height)?
        } else if index < left_frames {
            let step = index - (left_frames - transition_frames);
            let progress = (step as f32 + 1.0) / (transition_frames as f32 + 1.0);
            let from = left.picture(left_frames - transition_frames + step)?;
            let to = right.picture(step)?;
            let from = fit_canvas(from, left.width, left.height, width, height)?;
            let to = fit_canvas(to, right.width, right.height, width, height)?;
            blend_transition(&from, &to, width, height, spec, progress)?
        } else {
            let step = index - left_frames;
            let pixels = right.picture(step)?;
            fit_canvas(pixels, right.width, right.height, width, height)?
        };
        let (y, u, v) =
            color::rgb24_to_yuv420p(&packed_colour(&canvas), width as usize, height as usize)?;
        let pts_us = (index as u64) * 1_000_000 / u64::from(fps);
        let keyframe = index % 15 == 0;
        let (frame, _receipt) = encoder.encode_yuv420p(&topology, &y, &u, &v, pts_us, keyframe);
        video_samples.push((frame.avcc_sample, frame.keyframe));
    }
    let audio_tracks = extract_transition_audio(first, second, transition_frames, fps)?;
    let audio = write_container_atomic(
        output,
        width,
        height,
        fps,
        &avcc,
        &video_samples,
        &audio_tracks,
    )?;
    Ok(RenderReport {
        output: output.to_path_buf(),
        frames: video_samples.len() as u32,
        width,
        height,
        fps,
        audio,
    })
}

fn samples_per_channel(track: &mp4::Mp4Track) -> u32 {
    if track.sizes.is_empty() {
        1024
    } else {
        (track.duration_ticks / track.sizes.len() as u64).max(1) as u32
    }
}

fn lead_ms(transition_frames: usize, fps: u32) -> u64 {
    if fps == 0 {
        return 0;
    }
    (transition_frames as u64 * 1000) / u64::from(fps)
}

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

fn packed_colour(canvas: &[u8]) -> Vec<u8> {
    let mut colour = Vec::with_capacity(canvas.len() / 4 * 3);
    for pixel in canvas.chunks_exact(4) {
        colour.extend_from_slice(&pixel[0..3]);
    }
    colour
}

const SCENE_CHANGE_MS: u64 = 1000;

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

fn finite_f32(value: &Value, name: &str) -> R<f32> {
    let number = value
        .as_f64()
        .ok_or_else(|| format!("Field '{name}' must be a finite number"))?;
    if !number.is_finite() {
        return Err(format!("Field '{name}' must be a finite number"));
    }
    Ok(number as f32)
}

fn optional_number(value: &Value, name: &str) -> R<Option<f64>> {
    let Some(found) = value.get(name) else {
        return Ok(None);
    };
    if found.is_null() {
        return Ok(None);
    }
    let number = found
        .as_f64()
        .ok_or_else(|| format!("Field '{name}' must be a finite number"))?;
    if !number.is_finite() {
        return Err(format!("Field '{name}' must be a finite number"));
    }
    Ok(Some(number))
}

fn number<T: Into<f64>>(value: &Value, name: &str, default: T) -> R<f64> {
    Ok(optional_number(value, name)?.unwrap_or_else(|| default.into()))
}

fn optional_u32(value: &Value, name: &str) -> R<Option<u32>> {
    let Some(found) = value.get(name) else {
        return Ok(None);
    };
    if found.is_null() {
        return Ok(None);
    }
    let n = found
        .as_u64()
        .ok_or_else(|| format!("Field '{name}' must be a non-negative integer"))?;
    let v = u32::try_from(n).map_err(|_| format!("Field '{name}' exceeds range"))?;
    Ok(Some(v))
}

fn optional_text(value: &Value, name: &str) -> R<Option<String>> {
    let Some(found) = value.get(name) else {
        return Ok(None);
    };
    if found.is_null() {
        return Ok(None);
    }
    let text = found
        .as_str()
        .ok_or_else(|| format!("Field '{name}' must be a string"))?;
    Ok(Some(text.to_string()))
}

fn optional_flag(value: &Value, name: &str) -> R<Option<bool>> {
    let Some(found) = value.get(name) else {
        return Ok(None);
    };
    if found.is_null() {
        return Ok(None);
    }
    let flag = found
        .as_bool()
        .ok_or_else(|| format!("Field '{name}' must be a boolean"))?;
    Ok(Some(flag))
}

fn flag(value: &Value, name: &str) -> R<bool> {
    Ok(optional_flag(value, name)?.unwrap_or(false))
}

fn colour(value: &Value, name: &str, default: [u8; 3]) -> R<[u8; 3]> {
    match value.get(name) {
        Some(found) if !found.is_null() => parse_colour_value(found, name),
        _ => Ok(default),
    }
}

fn parse_colour_value(value: &Value, name: &str) -> R<[u8; 3]> {
    if let Some(items) = value.as_array() {
        if items.len() != 3 {
            return Err(format!("Field '{name}' must have 3 colour channels"));
        }
        let mut out = [0u8; 3];
        for (channel, item) in items.iter().enumerate() {
            let v = item
                .as_u64()
                .ok_or_else(|| format!("Field '{name}' channel {channel} must be 0..=255"))?;
            if v > 255 {
                return Err(format!("Field '{name}' channel {channel} must be 0..=255"));
            }
            out[channel] = v as u8;
        }
        return Ok(out);
    }
    if let Some(text) = value.as_str() {
        return named_colour(text)
            .ok_or_else(|| format!("Field '{name}' carries unknown colour '{text}'"));
    }
    Err(format!(
        "Field '{name}' must be a colour name, #RRGGBB hex string, or [r, g, b] array"
    ))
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

/// Pure-Rust still image decoders (PNG with full DEFLATE inflate, PPM/PGM/PAM, BMP, TGA).
mod still_image {
    use super::R;
    use std::fs;
    use std::path::Path;

    const PNG_SIG: [u8; 8] = [137, 80, 78, 71, 13, 10, 26, 10];

    pub fn is_still_image(path: &Path) -> R<bool> {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase());
        if matches!(
            ext.as_deref(),
            Some("png" | "ppm" | "pgm" | "pam" | "bmp" | "tga")
        ) {
            return Ok(true);
        }
        let mut head = [0u8; 8];
        let mut file = fs::File::open(path)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        let n = std::io::Read::read(&mut file, &mut head)
            .map_err(|e| format!("Cannot read {}: {e}", path.display()))?;
        Ok(
            (n >= 8 && head == PNG_SIG)
                || (n >= 2 && &head[..2] == b"BM")
                || (n >= 3
                    && matches!(&head[..2], b"P3" | b"P5" | b"P6" | b"P7")
                    && head[2].is_ascii_whitespace()),
        )
    }

    pub fn decode(path: &Path) -> R<Option<(u32, u32, Vec<u8>)>> {
        if !is_still_image(path)? {
            return Ok(None);
        }
        let bytes = fs::read(path)
            .map_err(|e| format!("Cannot read image {}: {e}", path.display()))?;
        if bytes.starts_with(&PNG_SIG) {
            return decode_png(&bytes).map(Some);
        }
        if bytes.len() >= 2 && &bytes[..2] == b"BM" {
            return decode_bmp(&bytes).map(Some);
        }
        if bytes.len() >= 3
            && matches!(&bytes[..2], b"P3" | b"P5" | b"P6" | b"P7")
            && bytes[2].is_ascii_whitespace()
        {
            return decode_pnm(&bytes).map(Some);
        }
        if path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("tga"))
        {
            return decode_tga(&bytes).map(Some);
        }
        Err(format!(
            "Unrecognized or corrupt image file: {}",
            path.display()
        ))
    }

    fn crc32(bytes: &[u8]) -> u32 {
        let mut crc = 0xFFFF_FFFFu32;
        for &byte in bytes {
            crc ^= u32::from(byte);
            for _ in 0..8 {
                crc = if crc & 1 != 0 {
                    (crc >> 1) ^ 0xEDB8_8320
                } else {
                    crc >> 1
                };
            }
        }
        !crc
    }

    fn adler32(bytes: &[u8]) -> u32 {
        let (mut a, mut b) = (1u32, 0u32);
        for &byte in bytes {
            a = (a + u32::from(byte)) % 65_521;
            b = (b + a) % 65_521;
        }
        (b << 16) | a
    }

    struct LsbBits<'a> {
        data: &'a [u8],
        byte_pos: usize,
        bit_buf: u32,
        bit_count: u8,
    }

    impl<'a> LsbBits<'a> {
        fn new(data: &'a [u8]) -> Self {
            Self {
                data,
                byte_pos: 0,
                bit_buf: 0,
                bit_count: 0,
            }
        }

        fn ensure(&mut self, count: u8) -> R<()> {
            while self.bit_count < count {
                let Some(&byte) = self.data.get(self.byte_pos) else {
                    return Err("Truncated deflate stream".into());
                };
                self.byte_pos += 1;
                self.bit_buf |= u32::from(byte) << self.bit_count;
                self.bit_count += 8;
            }
            Ok(())
        }

        fn read_bits(&mut self, count: u8) -> R<u32> {
            if count == 0 {
                return Ok(0);
            }
            self.ensure(count)?;
            let mask = (1u32 << count) - 1;
            let value = self.bit_buf & mask;
            self.bit_buf >>= count;
            self.bit_count -= count;
            Ok(value)
        }

        fn align_byte(&mut self) {
            let drop = self.bit_count % 8;
            self.bit_buf >>= drop;
            self.bit_count -= drop;
        }

        fn read_u16_le(&mut self) -> R<u16> {
            let lo = self.read_bits(8)? as u16;
            let hi = self.read_bits(8)? as u16;
            Ok(lo | (hi << 8))
        }

        fn read_exact_bytes(&mut self, len: usize, out: &mut Vec<u8>) -> R<()> {
            self.align_byte();
            let mut remaining = len;
            while remaining > 0 && self.bit_count >= 8 {
                out.push((self.bit_buf & 0xFF) as u8);
                self.bit_buf >>= 8;
                self.bit_count -= 8;
                remaining -= 1;
            }
            let end = self
                .byte_pos
                .checked_add(remaining)
                .ok_or("Deflate stored block overflow")?;
            let slice = self
                .data
                .get(self.byte_pos..end)
                .ok_or("Truncated deflate stored block")?;
            out.extend_from_slice(slice);
            self.byte_pos = end;
            Ok(())
        }
    }

    struct Huffman {
        counts: [u16; 16],
        symbols: Vec<u16>,
    }

    impl Huffman {
        fn from_lengths(lengths: &[u8]) -> R<Self> {
            let mut counts = [0u16; 16];
            for &len in lengths {
                if len as usize >= 16 {
                    return Err("Invalid Huffman code length".into());
                }
                if len > 0 {
                    counts[len as usize] += 1;
                }
            }
            let mut offsets = [0usize; 16];
            let mut total = 0usize;
            for bits in 1..16 {
                offsets[bits] = total;
                total += usize::from(counts[bits]);
            }
            let mut symbols = vec![0u16; total];
            for (symbol, &len) in lengths.iter().enumerate() {
                if len > 0 {
                    let pos = offsets[len as usize];
                    symbols[pos] = symbol as u16;
                    offsets[len as usize] += 1;
                }
            }
            Ok(Self { counts, symbols })
        }

        fn decode(&self, bits: &mut LsbBits<'_>) -> R<u16> {
            let mut code = 0i32;
            let mut first = 0i32;
            let mut index = 0usize;
            for len in 1..16 {
                code |= bits.read_bits(1)? as i32;
                let count = i32::from(self.counts[len]);
                if code - count < first {
                    return self
                        .symbols
                        .get(index + (code - first) as usize)
                        .copied()
                        .ok_or_else(|| "Corrupt Huffman symbol".into());
                }
                index += count as usize;
                first = (first + count) << 1;
                code <<= 1;
            }
            Err("Invalid Huffman code in deflate stream".into())
        }
    }

    fn zlib_inflate(data: &[u8]) -> R<Vec<u8>> {
        if data.len() < 6 {
            return Err("Truncated zlib stream".into());
        }
        let cmf = data[0];
        let flg = data[1];
        if (cmf & 0x0F) != 8 || ((u16::from(cmf) << 8) | u16::from(flg)) % 31 != 0 {
            return Err("Invalid zlib header".into());
        }
        let mut start = 2usize;
        if (flg & 0x20) != 0 {
            start += 4;
        }
        if start + 4 > data.len() {
            return Err("Truncated zlib payload".into());
        }
        let mut bits = LsbBits::new(&data[start..data.len() - 4]);
        let mut out = Vec::new();
        const LEN_BASE: [usize; 29] = [
            3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99,
            115, 131, 163, 195, 227, 258,
        ];
        const LEN_EXTRA: [u8; 29] = [
            0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
        ];
        const DIST_BASE: [usize; 30] = [
            1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025,
            1537, 2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
        ];
        const DIST_EXTRA: [u8; 30] = [
            0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12,
            12, 13, 13,
        ];
        const CL_ORDER: [usize; 19] = [
            16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
        ];

        loop {
            let bfinal = bits.read_bits(1)?;
            let btype = bits.read_bits(2)?;
            match btype {
                0 => {
                    bits.align_byte();
                    let len = bits.read_u16_le()?;
                    let nlen = bits.read_u16_le()?;
                    if len != !nlen {
                        return Err("Corrupt stored deflate block".into());
                    }
                    bits.read_exact_bytes(usize::from(len), &mut out)?;
                }
                1 | 2 => {
                    let (lit_tree, dist_tree) = if btype == 1 {
                        let mut lit_len = [0u8; 288];
                        lit_len[..144].fill(8);
                        lit_len[144..256].fill(9);
                        lit_len[256..280].fill(7);
                        lit_len[280..288].fill(8);
                        let dist_len = [5u8; 32];
                        (
                            Huffman::from_lengths(&lit_len)?,
                            Huffman::from_lengths(&dist_len)?,
                        )
                    } else {
                        let hlit = bits.read_bits(5)? as usize + 257;
                        let hdist = bits.read_bits(5)? as usize + 1;
                        let hclen = bits.read_bits(4)? as usize + 4;
                        let mut cl_lengths = [0u8; 19];
                        for i in 0..hclen {
                            cl_lengths[CL_ORDER[i]] = bits.read_bits(3)? as u8;
                        }
                        let cl_tree = Huffman::from_lengths(&cl_lengths)?;
                        let mut lengths = Vec::with_capacity(hlit + hdist);
                        while lengths.len() < hlit + hdist {
                            let sym = cl_tree.decode(&mut bits)?;
                            match sym {
                                0..=15 => lengths.push(sym as u8),
                                16 => {
                                    let prev = *lengths
                                        .last()
                                        .ok_or("Invalid deflate repeat code")?;
                                    let repeat = bits.read_bits(2)? as usize + 3;
                                    lengths.extend(std::iter::repeat_n(prev, repeat));
                                }
                                17 => {
                                    let repeat = bits.read_bits(3)? as usize + 3;
                                    lengths.extend(std::iter::repeat_n(0u8, repeat));
                                }
                                18 => {
                                    let repeat = bits.read_bits(7)? as usize + 11;
                                    lengths.extend(std::iter::repeat_n(0u8, repeat));
                                }
                                _ => return Err("Invalid deflate code-length symbol".into()),
                            }
                        }
                        if lengths.len() > hlit + hdist {
                            return Err("Deflate code lengths overflow header".into());
                        }
                        (
                            Huffman::from_lengths(&lengths[..hlit])?,
                            Huffman::from_lengths(&lengths[hlit..])?,
                        )
                    };
                    loop {
                        let sym = lit_tree.decode(&mut bits)?;
                        if sym < 256 {
                            out.push(sym as u8);
                        } else if sym == 256 {
                            break;
                        } else if sym <= 285 {
                            let idx = (sym - 257) as usize;
                            let length = LEN_BASE[idx] + bits.read_bits(LEN_EXTRA[idx])? as usize;
                            let dist_sym = dist_tree.decode(&mut bits)? as usize;
                            if dist_sym >= 30 {
                                return Err("Invalid deflate distance symbol".into());
                            }
                            let dist = DIST_BASE[dist_sym]
                                + bits.read_bits(DIST_EXTRA[dist_sym])? as usize;
                            if dist == 0 || dist > out.len() {
                                return Err("Invalid deflate back-reference distance".into());
                            }
                            for _ in 0..length {
                                let byte = out[out.len() - dist];
                                out.push(byte);
                            }
                        } else {
                            return Err("Invalid deflate literal/length symbol".into());
                        }
                    }
                }
                _ => return Err("Invalid deflate block type".into()),
            }
            if bfinal != 0 {
                break;
            }
        }
        let expected_adler =
            u32::from_be_bytes(data[data.len() - 4..].try_into().unwrap());
        if adler32(&out) != expected_adler {
            return Err("Zlib Adler-32 checksum mismatch".into());
        }
        Ok(out)
    }

    fn paeth(a: u8, b: u8, c: u8) -> u8 {
        let (a, b, c) = (i32::from(a), i32::from(b), i32::from(c));
        let p = a + b - c;
        let pa = (p - a).abs();
        let pb = (p - b).abs();
        let pc = (p - c).abs();
        if pa <= pb && pa <= pc {
            a as u8
        } else if pb <= pc {
            b as u8
        } else {
            c as u8
        }
    }

    fn unfilter_pass(
        raw: &[u8],
        cursor: &mut usize,
        width: usize,
        height: usize,
        bits_per_pixel: usize,
    ) -> R<Vec<u8>> {
        let stride = (width * bits_per_pixel).div_ceil(8);
        let bpp = bits_per_pixel.div_ceil(8).max(1);
        let mut out = vec![0u8; stride * height];
        for y in 0..height {
            let filter = *raw.get(*cursor).ok_or("Truncated PNG scanline")?;
            *cursor += 1;
            let src = raw
                .get(*cursor..*cursor + stride)
                .ok_or("Truncated PNG scanline bytes")?;
            *cursor += stride;
            let row_start = y * stride;
            for i in 0..stride {
                let a = if i >= bpp { out[row_start + i - bpp] } else { 0 };
                let b = if y > 0 { out[row_start - stride + i] } else { 0 };
                let c = if y > 0 && i >= bpp {
                    out[row_start - stride + i - bpp]
                } else {
                    0
                };
                out[row_start + i] = match filter {
                    0 => src[i],
                    1 => src[i].wrapping_add(a),
                    2 => src[i].wrapping_add(b),
                    3 => src[i].wrapping_add(((u16::from(a) + u16::from(b)) >> 1) as u8),
                    4 => src[i].wrapping_add(paeth(a, b, c)),
                    other => return Err(format!("Unsupported PNG scanline filter {other}")),
                };
            }
        }
        Ok(out)
    }

    fn sample_bits(row: &[u8], index: usize, bit_depth: u8) -> u16 {
        match bit_depth {
            1 => u16::from((row[index / 8] >> (7 - (index % 8))) & 1),
            2 => u16::from((row[index / 4] >> (6 - (index % 4) * 2)) & 3),
            4 => u16::from((row[index / 2] >> (4 - (index % 2) * 4)) & 15),
            8 => u16::from(row[index]),
            16 => u16::from_be_bytes([row[index * 2], row[index * 2 + 1]]),
            _ => 0,
        }
    }

    fn scale_to_u8(val: u16, bit_depth: u8) -> u8 {
        match bit_depth {
            1 => if val != 0 { 255 } else { 0 },
            2 => (val * 85) as u8,
            4 => (val * 17) as u8,
            8 => val as u8,
            16 => (val >> 8) as u8,
            _ => 0,
        }
    }

    fn decode_png_row_pixel(
        row: &[u8],
        x: usize,
        color_type: u8,
        bit_depth: u8,
        palette: &[[u8; 3]],
        trns: &[u8],
    ) -> R<[u8; 4]> {
        match color_type {
            0 => {
                let g = sample_bits(row, x, bit_depth);
                let g8 = scale_to_u8(g, bit_depth);
                let a = if trns.len() >= 2
                    && g == u16::from_be_bytes([trns[0], trns[1]])
                {
                    0
                } else {
                    255
                };
                Ok([g8, g8, g8, a])
            }
            2 => {
                let r = sample_bits(row, x * 3, bit_depth);
                let g = sample_bits(row, x * 3 + 1, bit_depth);
                let b = sample_bits(row, x * 3 + 2, bit_depth);
                let a = if trns.len() >= 6
                    && r == u16::from_be_bytes([trns[0], trns[1]])
                    && g == u16::from_be_bytes([trns[2], trns[3]])
                    && b == u16::from_be_bytes([trns[4], trns[5]])
                {
                    0
                } else {
                    255
                };
                Ok([
                    scale_to_u8(r, bit_depth),
                    scale_to_u8(g, bit_depth),
                    scale_to_u8(b, bit_depth),
                    a,
                ])
            }
            3 => {
                let idx = sample_bits(row, x, bit_depth) as usize;
                let rgb = *palette
                    .get(idx)
                    .ok_or("PNG palette index out of range")?;
                let a = trns.get(idx).copied().unwrap_or(255);
                Ok([rgb[0], rgb[1], rgb[2], a])
            }
            4 => {
                let g = scale_to_u8(sample_bits(row, x * 2, bit_depth), bit_depth);
                let a = scale_to_u8(sample_bits(row, x * 2 + 1, bit_depth), bit_depth);
                Ok([g, g, g, a])
            }
            6 => {
                let r = scale_to_u8(sample_bits(row, x * 4, bit_depth), bit_depth);
                let g = scale_to_u8(sample_bits(row, x * 4 + 1, bit_depth), bit_depth);
                let b = scale_to_u8(sample_bits(row, x * 4 + 2, bit_depth), bit_depth);
                let a = scale_to_u8(sample_bits(row, x * 4 + 3, bit_depth), bit_depth);
                Ok([r, g, b, a])
            }
            other => Err(format!("Unsupported PNG color type {other}")),
        }
    }

    fn decode_png(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
        if bytes.len() < 8 || bytes[..8] != PNG_SIG {
            return Err("Invalid PNG signature".into());
        }
        let mut at = 8usize;
        let mut ihdr: Option<(u32, u32, u8, u8, u8)> = None;
        let mut palette: Vec<[u8; 3]> = Vec::new();
        let mut trns: Vec<u8> = Vec::new();
        let mut idat: Vec<u8> = Vec::new();
        let mut saw_iend = false;

        while at + 12 <= bytes.len() {
            let len = u32::from_be_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
            let kind = &bytes[at + 4..at + 8];
            let data_start = at + 8;
            let data_end = data_start
                .checked_add(len)
                .ok_or("PNG chunk length overflow")?;
            if data_end + 4 > bytes.len() {
                return Err("Truncated PNG chunk".into());
            }
            let expected_crc =
                u32::from_be_bytes(bytes[data_end..data_end + 4].try_into().unwrap());
            if crc32(&bytes[at + 4..data_end]) != expected_crc {
                return Err("PNG chunk CRC mismatch".into());
            }
            let data = &bytes[data_start..data_end];
            match kind {
                b"IHDR" => {
                    if data.len() != 13 {
                        return Err("Invalid PNG IHDR chunk".into());
                    }
                    let w = u32::from_be_bytes(data[0..4].try_into().unwrap());
                    let h = u32::from_be_bytes(data[4..8].try_into().unwrap());
                    let bd = data[8];
                    let ct = data[9];
                    let comp = data[10];
                    let filt = data[11];
                    let interlace = data[12];
                    if w == 0 || h == 0 || comp != 0 || filt != 0 || interlace > 1 {
                        return Err("Unsupported PNG header parameters".into());
                    }
                    ihdr = Some((w, h, bd, ct, interlace));
                }
                b"PLTE" => {
                    if data.len() % 3 != 0 || data.len() > 256 * 3 {
                        return Err("Invalid PNG PLTE chunk".into());
                    }
                    for entry in data.chunks_exact(3) {
                        palette.push([entry[0], entry[1], entry[2]]);
                    }
                }
                b"tRNS" => {
                    trns = data.to_vec();
                }
                b"IDAT" => {
                    idat.extend_from_slice(data);
                }
                b"IEND" => {
                    saw_iend = true;
                    break;
                }
                _ => {}
            }
            at = data_end + 4;
        }
        if !saw_iend {
            return Err("PNG missing IEND chunk".into());
        }
        let (width, height, bit_depth, color_type, interlace) =
            ihdr.ok_or("PNG missing IHDR chunk")?;
        let channels: usize = match (color_type, bit_depth) {
            (0, 1 | 2 | 4 | 8 | 16) => 1,
            (2, 8 | 16) => 3,
            (3, 1 | 2 | 4 | 8) => 1,
            (4, 8 | 16) => 2,
            (6, 8 | 16) => 4,
            _ => return Err("Unsupported PNG color type and bit depth".into()),
        };
        let bits_per_pixel = channels * usize::from(bit_depth);
        let raw = zlib_inflate(&idat)?;
        let (w, h) = (width as usize, height as usize);
        let total = w
            .checked_mul(h)
            .and_then(|p| p.checked_mul(4))
            .ok_or("PNG image dimensions overflow")?;
        let mut rgba = vec![0u8; total];
        let mut cursor = 0usize;

        if interlace == 0 {
            let scan = unfilter_pass(&raw, &mut cursor, w, h, bits_per_pixel)?;
            let stride = (w * bits_per_pixel).div_ceil(8);
            for y in 0..h {
                let row = &scan[y * stride..(y + 1) * stride];
                for x in 0..w {
                    let px = decode_png_row_pixel(row, x, color_type, bit_depth, &palette, &trns)?;
                    let dst = (y * w + x) * 4;
                    rgba[dst..dst + 4].copy_from_slice(&px);
                }
            }
        } else {
            const ADAM7: [(usize, usize, usize, usize); 7] = [
                (0, 0, 8, 8),
                (4, 0, 8, 8),
                (0, 4, 4, 8),
                (2, 0, 4, 4),
                (0, 2, 2, 4),
                (1, 0, 2, 2),
                (0, 1, 1, 2),
            ];
            for &(x0, y0, dx, dy) in &ADAM7 {
                if x0 >= w || y0 >= h {
                    continue;
                }
                let pw = (w - x0).div_ceil(dx);
                let ph = (h - y0).div_ceil(dy);
                let scan = unfilter_pass(&raw, &mut cursor, pw, ph, bits_per_pixel)?;
                let stride = (pw * bits_per_pixel).div_ceil(8);
                for py in 0..ph {
                    let row = &scan[py * stride..(py + 1) * stride];
                    let y = y0 + py * dy;
                    for px_i in 0..pw {
                        let x = x0 + px_i * dx;
                        let px = decode_png_row_pixel(
                            row, px_i, color_type, bit_depth, &palette, &trns,
                        )?;
                        let dst = (y * w + x) * 4;
                        rgba[dst..dst + 4].copy_from_slice(&px);
                    }
                }
            }
        }
        Ok((width, height, rgba))
    }

    fn next_pnm_token<'a>(bytes: &'a [u8], pos: &mut usize) -> R<&'a str> {
        loop {
            while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
                *pos += 1;
            }
            if *pos < bytes.len() && bytes[*pos] == b'#' {
                while *pos < bytes.len() && bytes[*pos] != b'\n' {
                    *pos += 1;
                }
                continue;
            }
            break;
        }
        let start = *pos;
        while *pos < bytes.len() && !bytes[*pos].is_ascii_whitespace() && bytes[*pos] != b'#' {
            *pos += 1;
        }
        if start == *pos {
            return Err("Unexpected end of PNM header".into());
        }
        std::str::from_utf8(&bytes[start..*pos]).map_err(|_| "Invalid UTF-8 in PNM header".into())
    }

    fn decode_pnm(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
        let mut pos = 0usize;
        let magic = next_pnm_token(bytes, &mut pos)?;
        if magic == "P7" {
            let (mut width, mut height, mut depth, mut maxval) = (0u32, 0u32, 0usize, 0u32);
            loop {
                while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\r' | b'\n') {
                    pos += 1;
                }
                let line_start = pos;
                while pos < bytes.len() && bytes[pos] != b'\n' {
                    pos += 1;
                }
                let line = std::str::from_utf8(&bytes[line_start..pos])
                    .map_err(|_| "Invalid PAM header")?
                    .trim();
                if pos < bytes.len() && bytes[pos] == b'\n' {
                    pos += 1;
                }
                if line.starts_with('#') || line.is_empty() {
                    continue;
                }
                if line == "ENDHDR" {
                    break;
                }
                let mut parts = line.split_whitespace();
                match parts.next() {
                    Some("WIDTH") => {
                        width = parts
                            .next()
                            .ok_or("Missing PAM WIDTH")?
                            .parse()
                            .map_err(|_| "Invalid PAM WIDTH")?;
                    }
                    Some("HEIGHT") => {
                        height = parts
                            .next()
                            .ok_or("Missing PAM HEIGHT")?
                            .parse()
                            .map_err(|_| "Invalid PAM HEIGHT")?;
                    }
                    Some("DEPTH") => {
                        depth = parts
                            .next()
                            .ok_or("Missing PAM DEPTH")?
                            .parse()
                            .map_err(|_| "Invalid PAM DEPTH")?;
                    }
                    Some("MAXVAL") => {
                        maxval = parts
                            .next()
                            .ok_or("Missing PAM MAXVAL")?
                            .parse()
                            .map_err(|_| "Invalid PAM MAXVAL")?;
                    }
                    _ => {}
                }
            }
            if width == 0 || height == 0 || maxval != 255 || !matches!(depth, 1 | 3 | 4) {
                return Err("Unsupported PAM image parameters".into());
            }
            let count = (width as usize) * (height as usize);
            let payload = bytes
                .get(pos..pos + count * depth)
                .ok_or("Truncated PAM pixel data")?;
            let mut rgba = Vec::with_capacity(count * 4);
            for chunk in payload.chunks_exact(depth) {
                match depth {
                    1 => rgba.extend_from_slice(&[chunk[0], chunk[0], chunk[0], 255]),
                    3 => rgba.extend_from_slice(&[chunk[0], chunk[1], chunk[2], 255]),
                    4 => rgba.extend_from_slice(chunk),
                    _ => {}
                }
            }
            return Ok((width, height, rgba));
        }
        let width: u32 = next_pnm_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| "Invalid PNM width")?;
        let height: u32 = next_pnm_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| "Invalid PNM height")?;
        let maxval: u32 = next_pnm_token(bytes, &mut pos)?
            .parse()
            .map_err(|_| "Invalid PNM maxval")?;
        if width == 0 || height == 0 || maxval == 0 || maxval > 65535 {
            return Err("Invalid PNM dimensions or maxval".into());
        }
        let pixels = (width as usize)
            .checked_mul(height as usize)
            .ok_or("PNM dimensions overflow")?;
        let mut rgba = Vec::with_capacity(pixels * 4);
        match magic {
            "P3" => {
                for _ in 0..pixels {
                    let r: u32 = next_pnm_token(bytes, &mut pos)?
                        .parse()
                        .map_err(|_| "Invalid P3 sample")?;
                    let g: u32 = next_pnm_token(bytes, &mut pos)?
                        .parse()
                        .map_err(|_| "Invalid P3 sample")?;
                    let b: u32 = next_pnm_token(bytes, &mut pos)?
                        .parse()
                        .map_err(|_| "Invalid P3 sample")?;
                    rgba.extend_from_slice(&[
                        ((r * 255) / maxval).min(255) as u8,
                        ((g * 255) / maxval).min(255) as u8,
                        ((b * 255) / maxval).min(255) as u8,
                        255,
                    ]);
                }
            }
            "P5" | "P6" => {
                if pos >= bytes.len() || !bytes[pos].is_ascii_whitespace() {
                    return Err("Missing separator before PNM binary data".into());
                }
                pos += 1;
                let channels = if magic == "P6" { 3 } else { 1 };
                let bps = if maxval > 255 { 2 } else { 1 };
                let need = pixels * channels * bps;
                let payload = bytes
                    .get(pos..pos + need)
                    .ok_or("Truncated PNM binary data")?;
                let read_sample = |slice: &[u8]| -> u8 {
                    let v = if bps == 2 {
                        u32::from(u16::from_be_bytes([slice[0], slice[1]]))
                    } else {
                        u32::from(slice[0])
                    };
                    ((v * 255) / maxval).min(255) as u8
                };
                for pixel in payload.chunks_exact(channels * bps) {
                    if channels == 3 {
                        rgba.extend_from_slice(&[
                            read_sample(&pixel[0..bps]),
                            read_sample(&pixel[bps..bps * 2]),
                            read_sample(&pixel[bps * 2..bps * 3]),
                            255,
                        ]);
                    } else {
                        let g = read_sample(pixel);
                        rgba.extend_from_slice(&[g, g, g, 255]);
                    }
                }
            }
            other => return Err(format!("Unsupported PNM format {other}")),
        }
        Ok((width, height, rgba))
    }

    fn decode_bmp(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
        if bytes.len() < 54 || &bytes[..2] != b"BM" {
            return Err("Invalid BMP header".into());
        }
        let pixel_offset = u32::from_le_bytes(bytes[10..14].try_into().unwrap()) as usize;
        let dib_size = u32::from_le_bytes(bytes[14..18].try_into().unwrap());
        if dib_size < 40 {
            return Err("Unsupported BMP DIB header".into());
        }
        let width = i32::from_le_bytes(bytes[18..22].try_into().unwrap());
        let height_signed = i32::from_le_bytes(bytes[22..26].try_into().unwrap());
        let bpp = u16::from_le_bytes(bytes[28..30].try_into().unwrap());
        let compression = u32::from_le_bytes(bytes[30..34].try_into().unwrap());
        if width <= 0 || height_signed == 0 || !matches!(bpp, 24 | 32) || !matches!(compression, 0 | 3)
        {
            return Err("Unsupported BMP encoding or dimensions".into());
        }
        let w = width as usize;
        let h = height_signed.unsigned_abs() as usize;
        let top_down = height_signed < 0;
        let bytes_per_pixel = usize::from(bpp / 8);
        let row_stride = (w * bytes_per_pixel + 3) & !3;
        let needed = pixel_offset
            .checked_add(row_stride.checked_mul(h).ok_or("BMP size overflow")?)
            .ok_or("BMP size overflow")?;
        if needed > bytes.len() {
            return Err("Truncated BMP pixel data".into());
        }
        let mut rgba = vec![0u8; w * h * 4];
        for row in 0..h {
            let src_row = if top_down { row } else { h - 1 - row };
            let src_start = pixel_offset + src_row * row_stride;
            for x in 0..w {
                let p = &bytes[src_start + x * bytes_per_pixel..];
                let dst = (row * w + x) * 4;
                rgba[dst] = p[2];
                rgba[dst + 1] = p[1];
                rgba[dst + 2] = p[0];
                rgba[dst + 3] = if bytes_per_pixel == 4 { p[3] } else { 255 };
            }
        }
        Ok((w as u32, h as u32, rgba))
    }

    fn decode_tga(bytes: &[u8]) -> R<(u32, u32, Vec<u8>)> {
        if bytes.len() < 18 {
            return Err("Invalid TGA header".into());
        }
        let id_len = usize::from(bytes[0]);
        let color_map = bytes[1];
        let image_type = bytes[2];
        let width = u16::from_le_bytes([bytes[12], bytes[13]]) as usize;
        let height = u16::from_le_bytes([bytes[14], bytes[15]]) as usize;
        let depth = bytes[16];
        let descriptor = bytes[17];
        if color_map != 0
            || !matches!(image_type, 2 | 10)
            || width == 0
            || height == 0
            || !matches!(depth, 24 | 32)
        {
            return Err("Unsupported TGA format".into());
        }
        let bpp = usize::from(depth / 8);
        let mut pos = 18 + id_len;
        let total_pixels = width * height;
        let mut raw_pixels = Vec::with_capacity(total_pixels * 4);
        if image_type == 2 {
            let data = bytes
                .get(pos..pos + total_pixels * bpp)
                .ok_or("Truncated TGA pixel data")?;
            for px in data.chunks_exact(bpp) {
                raw_pixels.extend_from_slice(&[
                    px[2],
                    px[1],
                    px[0],
                    if bpp == 4 { px[3] } else { 255 },
                ]);
            }
        } else {
            while raw_pixels.len() < total_pixels * 4 {
                let header = *bytes.get(pos).ok_or("Truncated TGA RLE packet")?;
                pos += 1;
                let count = usize::from(header & 0x7F) + 1;
                if (header & 0x80) != 0 {
                    let px = bytes
                        .get(pos..pos + bpp)
                        .ok_or("Truncated TGA RLE pixel")?;
                    pos += bpp;
                    let rgba_px = [px[2], px[1], px[0], if bpp == 4 { px[3] } else { 255 }];
                    for _ in 0..count {
                        raw_pixels.extend_from_slice(&rgba_px);
                    }
                } else {
                    let data = bytes
                        .get(pos..pos + count * bpp)
                        .ok_or("Truncated TGA raw packet")?;
                    pos += count * bpp;
                    for px in data.chunks_exact(bpp) {
                        raw_pixels.extend_from_slice(&[
                            px[2],
                            px[1],
                            px[0],
                            if bpp == 4 { px[3] } else { 255 },
                        ]);
                    }
                }
            }
        }
        let top_down = (descriptor & 0x20) != 0;
        let mut out = vec![0u8; total_pixels * 4];
        for y in 0..height {
            let src_y = if top_down { y } else { height - 1 - y };
            let src = &raw_pixels[src_y * width * 4..(src_y + 1) * width * 4];
            out[y * width * 4..(y + 1) * width * 4].copy_from_slice(src);
        }
        Ok((width as u32, height as u32, out))
    }
}

/// Pure-Rust clean Matroska (`.mkv`) muxer carrying H.264 video and AAC/AC-3 audio
/// with strictly playback-only metadata (zero provenance elements).
mod matroska {
    use super::{EncodedAudioTrack, R};
    use crate::media_pipeline::mp4::AudioCodec;
    use std::fs::OpenOptions;
    use std::io::{Seek, SeekFrom, Write};
    use std::path::Path;

    fn vint_size(mut n: u64) -> R<Vec<u8>> {
        for width in 1..=8 {
            if n < ((1u64 << (7 * width)) - 1) {
                let mut out = vec![0u8; width];
                for byte in out.iter_mut().rev() {
                    *byte = n as u8;
                    n >>= 8;
                }
                out[0] |= 1 << (8 - width);
                return Ok(out);
            }
        }
        Err("EBML element exceeds format size".into())
    }

    fn elem(id: &[u8], data: &[u8]) -> R<Vec<u8>> {
        let mut out = Vec::with_capacity(id.len() + 8 + data.len());
        out.extend_from_slice(id);
        out.extend_from_slice(&vint_size(data.len() as u64)?);
        out.extend_from_slice(data);
        Ok(out)
    }

    fn uint_elem(id: &[u8], value: u64) -> R<Vec<u8>> {
        let bytes = value.to_be_bytes();
        let start = bytes.iter().position(|&b| b != 0).unwrap_or(7);
        elem(id, &bytes[start..])
    }

    fn simple_block(track: u64, rel_ms: i16, keyframe: bool, data: &[u8]) -> R<Vec<u8>> {
        let track_vint = vint_size(track)?;
        let mut body = Vec::with_capacity(track_vint.len() + 3 + data.len());
        body.extend_from_slice(&track_vint);
        body.extend_from_slice(&rel_ms.to_be_bytes());
        body.push(if keyframe { 0x80 } else { 0x00 });
        body.extend_from_slice(data);
        elem(&[0xA3], &body)
    }

    struct Packet<'a> {
        time_ms: u64,
        track: u64,
        keyframe: bool,
        data: &'a [u8],
    }

    pub fn write_mkv(
        path: &Path,
        width: u32,
        height: u32,
        fps: u32,
        avcc_record: &[u8],
        video_samples: &[(Vec<u8>, bool)],
        audio_tracks: &[EncodedAudioTrack],
    ) -> R<()> {
        let fps = fps.max(1);
        let mut ebml = Vec::new();
        ebml.extend(uint_elem(&[0x42, 0x86], 1)?);
        ebml.extend(uint_elem(&[0x42, 0xF7], 1)?);
        ebml.extend(uint_elem(&[0x42, 0xF2], 4)?);
        ebml.extend(uint_elem(&[0x42, 0xF3], 8)?);
        ebml.extend(elem(&[0x42, 0x82], b"matroska")?);
        ebml.extend(uint_elem(&[0x42, 0x87], 4)?);
        ebml.extend(uint_elem(&[0x42, 0x85], 2)?);

        let duration_ms = (video_samples.len() as f64) * 1000.0 / f64::from(fps);
        let mut info = Vec::new();
        info.extend(uint_elem(&[0x2A, 0xD7, 0xB1], 1_000_000)?);
        info.extend(elem(&[0x44, 0x89], &duration_ms.to_be_bytes())?);

        let mut video_settings = Vec::new();
        video_settings.extend(uint_elem(&[0xB0], u64::from(width))?);
        video_settings.extend(uint_elem(&[0xBA], u64::from(height))?);

        let mut video_track = Vec::new();
        video_track.extend(uint_elem(&[0xD7], 1)?);
        video_track.extend(uint_elem(&[0x73, 0xC5], 1)?);
        video_track.extend(uint_elem(&[0x83], 1)?);
        video_track.extend(uint_elem(&[0x88], 1)?);
        video_track.extend(uint_elem(&[0x23, 0xE3, 0x83], 1_000_000_000u64 / u64::from(fps))?);
        video_track.extend(elem(&[0x86], b"V_MPEG4/ISO/AVC")?);
        video_track.extend(elem(&[0x63, 0xA2], avcc_record)?);
        video_track.extend(elem(&[0xE0], &video_settings)?);

        let mut tracks_body = elem(&[0xAE], &video_track)?;

        for (idx, track) in audio_tracks.iter().enumerate() {
            let number = (idx + 2) as u64;
            let mut audio_settings = Vec::new();
            audio_settings.extend(elem(
                &[0xB5],
                &(f64::from(track.spec.sample_rate.max(1))).to_be_bytes(),
            )?);
            audio_settings.extend(uint_elem(&[0x9F], u64::from(track.spec.channels.max(1)))?);

            let mut entry = Vec::new();
            entry.extend(uint_elem(&[0xD7], number)?);
            entry.extend(uint_elem(&[0x73, 0xC5], number)?);
            entry.extend(uint_elem(&[0x83], 2)?);
            entry.extend(uint_elem(&[0x88], u64::from(idx == 0))?);
            entry.extend(elem(&[0x22, 0xB5, 0x9C], &track.spec.language_iso639_2)?);
            if !track.spec.name.is_empty() {
                entry.extend(elem(&[0x53, 0x6E], track.spec.name.as_bytes())?);
            }
            match &track.spec.codec {
                AudioCodec::Aac {
                    audio_specific_config,
                } => {
                    entry.extend(elem(&[0x86], b"A_AAC")?);
                    entry.extend(elem(&[0x63, 0xA2], audio_specific_config)?);
                }
                AudioCodec::Ac3 => {
                    entry.extend(elem(&[0x86], b"A_AC3")?);
                }
            }
            entry.extend(elem(&[0xE1], &audio_settings)?);
            tracks_body.extend(elem(&[0xAE], &entry)?);
        }

        let mut packets: Vec<Packet<'_>> = Vec::with_capacity(video_samples.len());
        for (i, (data, keyframe)) in video_samples.iter().enumerate() {
            let time_ms = ((i as u64) * 1000) / u64::from(fps);
            packets.push(Packet {
                time_ms,
                track: 1,
                keyframe: *keyframe,
                data,
            });
        }
        for (idx, track) in audio_tracks.iter().enumerate() {
            let number = (idx + 2) as u64;
            let rate = u64::from(track.spec.sample_rate.max(1));
            let mut ticks = 0u64;
            for (data, dur) in &track.samples {
                let time_ms = track.lead_ms + (ticks * 1000) / rate;
                packets.push(Packet {
                    time_ms,
                    track: number,
                    keyframe: true,
                    data,
                });
                ticks = ticks.saturating_add(u64::from((*dur).max(1)));
            }
        }
        packets.sort_by_key(|p| (p.time_ms, p.track));

        let mut file = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .open(path)
            .map_err(|e| format!("Cannot create MKV output {}: {e}", path.display()))?;
        file.write_all(&elem(&[0x1A, 0x45, 0xDF, 0xA3], &ebml)?)
            .map_err(|e| e.to_string())?;
        let seg_size_offset = file.stream_position().map_err(|e| e.to_string())? + 4;
        file.write_all(&[0x18, 0x53, 0x80, 0x67, 0x01, 0, 0, 0, 0, 0, 0, 0])
            .map_err(|e| e.to_string())?;
        let seg_payload_start = file.stream_position().map_err(|e| e.to_string())?;
        file.write_all(&elem(&[0x15, 0x49, 0xA9, 0x66], &info)?)
            .map_err(|e| e.to_string())?;
        file.write_all(&elem(&[0x16, 0x54, 0xAE, 0x6B], &tracks_body)?)
            .map_err(|e| e.to_string())?;

        let mut cluster_start: Option<u64> = None;
        let mut cluster_body: Vec<u8> = Vec::new();
        for pkt in &packets {
            let start_new = match cluster_start {
                None => true,
                Some(base) => {
                    (pkt.track == 1 && pkt.keyframe && pkt.time_ms > base)
                        || pkt.time_ms.saturating_sub(base) > 1000
                }
            };
            if start_new {
                if !cluster_body.is_empty() {
                    file.write_all(&elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body)?)
                        .map_err(|e| e.to_string())?;
                    cluster_body.clear();
                }
                cluster_start = Some(pkt.time_ms);
                cluster_body.extend(uint_elem(&[0xE7], pkt.time_ms)?);
            }
            let base = cluster_start.unwrap_or(0);
            let rel = (pkt.time_ms as i64 - base as i64).clamp(i64::from(i16::MIN), i64::from(i16::MAX)) as i16;
            cluster_body.extend(simple_block(pkt.track, rel, pkt.keyframe, pkt.data)?);
        }
        if !cluster_body.is_empty() {
            file.write_all(&elem(&[0x1F, 0x43, 0xB6, 0x75], &cluster_body)?)
                .map_err(|e| e.to_string())?;
        }

        let end = file.stream_position().map_err(|e| e.to_string())?;
        let seg_payload_len = end.saturating_sub(seg_payload_start);
        let mut encoded_size = seg_payload_len.to_be_bytes();
        encoded_size[0] |= 0x01;
        file.seek(SeekFrom::Start(seg_size_offset))
            .map_err(|e| e.to_string())?;
        file.write_all(&encoded_size).map_err(|e| e.to_string())?;
        file.flush().map_err(|e| e.to_string())?;
        Ok(())
    }
}
