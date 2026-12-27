//! Live closed-caption and subtitle burn-in: a CEA-608/708 stream and
//! recording injector.
//!
//! The module carries a caption track through live and recorded output two
//! ways at once. A track is muxed into the output as a timed-text subtitle
//! track (MP4 `sbtl`/`tx3g`, sidecars in SRT, WebVTT, ASS and TTML) and,
//! optionally, burned into picture frames as styled glyphs: font size, line
//! spacing, position, horizontal anchor, margins, offsets, fill and edge
//! colours with their opacities, and an optional background box with its
//! colour, opacity and padding. A CEA-608 or CEA-708 capture dump is decoded
//! into the same cue model, so a recorded caption stream and a sidecar file
//! take the same road from here on.
//!
//! Nothing is baked into the module: every dimension of the presentation,
//! every timing field and the resource option are runtime parameters, and
//! the module states no limit on the number of cues, lines, characters,
//! packets or frames it will take. The built-in lettering is the product's
//! own bitmap face; a character the face does not carry is drawn as an
//! open box so a missing glyph is visible instead of silent.
//!
//! Outputs are written through a staged file that is published only after
//! the bytes are on disk, an existing destination or a symlink at it is
//! refused unless `overwrite` is set, a `..` component in the output path is
//! refused, and the finished file is re-read and sized before the operation
//! answers. Container output carries no encoder signature and no playback
//! metadata beyond the caption track itself.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;

use crate::captions_engine;
use crate::color_scopes::{self, VideoSelection};
use crate::memory_budget;
use crate::motion_graphics::{self as lettering, Font, Glyph, GlyphCoverage};

/// The operation error channel: one human sentence per failure.
pub type R<T> = Result<T, String>;

/// One RGB colour held as 8-bit samples.
pub type Rgb = [u8; 3];

/// The actions the operation answers.
pub const ACTIONS: &[&str] = &["report", "preview", "burn", "inject", "decode_cea"];

/// The output formats the muxing actions write.
pub const FORMATS: &[&str] = &["srt", "vtt", "ass", "ttml", "mp4"];

/// The sidecar extensions a caption source may carry.
const SIDECAR_EXTENSIONS: &[&str] = &["srt", "vtt", "ass", "ssa", "ttml", "xml", "scc", "mcc"];

/// The sidecar extensions that hold a CEA capture.
const CEA_SOURCE_EXTENSIONS: &[&str] = &["scc", "mcc"];

/// The CEA-608 channel names a capture may name.
const CEA_CHANNELS: &[&str] = &["cc1", "cc2", "cc3", "cc4", "708"];

/// The number of rows in the built-in lettering cell.
const CELL_ROWS: u32 = 7;

/// The advance width the built-in lettering carries for one character cell.
const CELL_ADVANCE: f64 = 6.0;

/// The vertical band a caption block occupies on the picture.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Position {
    Top,
    Middle,
    Bottom,
}

/// The horizontal alignment of a caption block against the picture edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Anchor {
    Left,
    Center,
    Right,
}

impl Position {
    /// Read a position from its setting value.
    pub fn parse(text: &str) -> R<Position> {
        match text.trim() {
            "top" => Ok(Position::Top),
            "middle" => Ok(Position::Middle),
            "bottom" => Ok(Position::Bottom),
            other => Err(format!("Unknown caption position {other:?}")),
        }
    }
}

impl Anchor {
    /// Read a horizontal anchor from its setting value.
    pub fn parse(text: &str) -> R<Anchor> {
        match text.trim() {
            "left" => Ok(Anchor::Left),
            "center" => Ok(Anchor::Center),
            "right" => Ok(Anchor::Right),
            other => Err(format!("Unknown caption anchor {other:?}")),
        }
    }
}

/// The caption presentation style.
///
/// Every field is a runtime parameter. The defaults here are the shipped
/// starting point; the settings registry, the command line, the RPC surface
/// and the GUI all override them, and no field carries a ceiling of its own.
#[derive(Clone, Debug, PartialEq)]
pub struct Style {
    /// The blank-canvas width in pixels. A decoded video picture supplies
    /// its own geometry instead.
    pub width: u32,
    /// The blank-canvas height in pixels.
    pub height: u32,
    /// The target letter height in pixels; the lettering is drawn at the
    /// smallest whole-cell scale that reaches it.
    pub font_size: u32,
    /// Extra pixels between two lines of one block.
    pub line_spacing: u32,
    /// The vertical band the caption occupies.
    pub position: Position,
    /// The horizontal alignment of the caption.
    pub anchor: Anchor,
    /// The margin kept from the left and right picture edge.
    pub margin_x: u32,
    /// The margin kept from the top and bottom picture edge.
    pub margin_y: u32,
    /// A fine shift of the caption in pixels, added after the anchor.
    pub offset_x: i32,
    /// A fine shift of the caption in pixels, added after the anchor.
    pub offset_y: i32,
    /// Break the text at this many characters per line; zero breaks where
    /// the measured text meets the usable picture width.
    pub wrap_chars: usize,
    /// The letter colour.
    pub fill_color: Rgb,
    /// The letter opacity, from fully transparent to fully opaque.
    pub fill_opacity: f32,
    /// The outline colour drawn around every letter.
    pub edge_color: Rgb,
    /// The outline width in pixels; zero draws no outline.
    pub edge_width: u32,
    /// The outline opacity.
    pub edge_opacity: f32,
    /// Whether a filled box is drawn behind the caption.
    pub background_box: bool,
    /// The box colour.
    pub background_color: Rgb,
    /// The box opacity.
    pub background_opacity: f32,
    /// The box padding in pixels on each side.
    pub box_padding_x: u32,
    /// The box padding in pixels above and below.
    pub box_padding_y: u32,
    /// The picture colour where no video picture is decoded.
    pub canvas_color: Rgb,
}

impl Default for Style {
    fn default() -> Style {
        Style {
            width: 1280,
            height: 720,
            font_size: 28,
            line_spacing: 0,
            position: Position::Bottom,
            anchor: Anchor::Center,
            margin_x: 0,
            margin_y: 0,
            offset_x: 0,
            offset_y: 0,
            wrap_chars: 0,
            fill_color: [255, 255, 255],
            fill_opacity: 1.0,
            edge_color: [0, 0, 0],
            edge_width: 0,
            edge_opacity: 1.0,
            background_box: false,
            background_color: [0, 0, 0],
            background_opacity: 0.5,
            box_padding_x: 8,
            box_padding_y: 4,
            canvas_color: [0, 0, 0],
        }
    }
}

impl Style {
    /// The whole-cell scale the lettering is drawn at for the requested
    /// letter height.
    pub fn glyph_scale(&self) -> u32 {
        ((self.font_size + CELL_ROWS - 1) / CELL_ROWS).max(1)
    }

    /// The width the caption text may use inside the picture.
    pub fn usable_width(&self, canvas_width: u32) -> u32 {
        canvas_width
            .saturating_sub(self.margin_x.saturating_mul(2))
            .max(1)
    }

    /// The style as one JSON document, for a report.
    pub fn to_json(&self) -> Value {
        json!({
            "width": self.width,
            "height": self.height,
            "font_size": self.font_size,
            "line_spacing": self.line_spacing,
            "position": match self.position {
                Position::Top => "top",
                Position::Middle => "middle",
                Position::Bottom => "bottom",
            },
            "anchor": match self.anchor {
                Anchor::Left => "left",
                Anchor::Center => "center",
                Anchor::Right => "right",
            },
            "margin_x": self.margin_x,
            "margin_y": self.margin_y,
            "offset_x": self.offset_x,
            "offset_y": self.offset_y,
            "wrap_chars": self.wrap_chars,
            "fill_color": format!("#{:02X}{:02X}{:02X}", self.fill_color[0], self.fill_color[1], self.fill_color[2]),
            "fill_opacity": self.fill_opacity,
            "edge_color": format!("#{:02X}{:02X}{:02X}", self.edge_color[0], self.edge_color[1], self.edge_color[2]),
            "edge_width": self.edge_width,
            "edge_opacity": self.edge_opacity,
            "background_box": self.background_box,
            "background_color": format!("#{:02X}{:02X}{:02X}", self.background_color[0], self.background_color[1], self.background_color[2]),
            "background_opacity": self.background_opacity,
            "box_padding_x": self.box_padding_x,
            "box_padding_y": self.box_padding_y,
            "canvas_color": format!("#{:02X}{:02X}{:02X}", self.canvas_color[0], self.canvas_color[1], self.canvas_color[2]),
        })
    }
}

/// The fields every action reads, on top of `action` and `source`.
const COMMON_FIELDS: &[&str] = &[
    "action",
    "source",
    "cea_channel",
    "yolo",
    "width",
    "height",
    "font_size",
    "line_spacing",
    "position",
    "anchor",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "wrap_chars",
    "fill_color",
    "fill_opacity",
    "edge_color",
    "edge_width",
    "edge_opacity",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
];

/// The fields one action reads, in allow-list order.
///
/// The style fields ride along with every action so a persisted caption
/// style survives a settings merge into any action; the actions that do not
/// render simply do not read them.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    let mut allowed: Vec<&'static str> = COMMON_FIELDS.to_vec();
    match action {
        "report" => allowed.push("timestamp_ms"),
        "preview" => allowed.extend_from_slice(&["video", "output", "timestamp_ms", "overwrite"]),
        "burn" => allowed.extend_from_slice(&[
            "video",
            "output",
            "frame",
            "timestamp_ms",
            "overwrite",
        ]),
        "inject" => allowed.extend_from_slice(&[
            "video",
            "output",
            "format",
            "strip_metadata",
            "overwrite",
        ]),
        "decode_cea" => allowed.extend_from_slice(&[
            "output",
            "format",
            "strip_metadata",
            "overwrite",
        ]),
        other => return Err(format!("Unknown caption burn-in action {other}")),
    }
    // The table is built in a fixed order; hand it back in that order so two
    // callers never disagree about what the list contains.
    allowed.sort_unstable();
    Ok(Box::leak(allowed.into_boxed_slice()))
}

// ---------------------------------------------------------------------------
// Field reading
// ---------------------------------------------------------------------------

fn text_field(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) if !text.trim().is_empty() => Ok(Some(text.trim().to_string())),
        Some(Value::String(_)) => Err(format!("The {key} field must not be empty")),
        Some(_) => Err(format!("The {key} field must be text")),
    }
}

fn path_field(input: &Value, key: &str) -> R<Option<PathBuf>> {
    text_field(input, key).map(|value| value.map(PathBuf::from))
}

fn required_path(input: &Value, key: &str, what: &str) -> R<PathBuf> {
    path_field(input, key)?
        .ok_or_else(|| format!("The {what} names a file with {key}"))
}

fn uint_field(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) if number.is_u64() => Ok(Some(number.as_u64().unwrap())),
        Some(Value::Number(number)) if number.is_f64() && number.as_f64().unwrap().fract() == 0.0 => {
            let value = number.as_f64().unwrap();
            if value < 0.0 || value > u64::MAX as f64 {
                return Err(format!("The {key} field is out of range"));
            }
            Ok(Some(value as u64))
        }
        Some(Value::String(text)) => text
            .trim()
            .parse::<u64>()
            .map(Some)
            .map_err(|_| format!("The {key} field must be a whole number")),
        Some(_) => Err(format!("The {key} field must be a whole number")),
    }
}

fn int_field(input: &Value, key: &str) -> R<Option<i64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) if number.is_i64() => Ok(Some(number.as_i64().unwrap())),
        Some(Value::Number(number)) if number.is_f64() && number.as_f64().unwrap().fract() == 0.0 => {
            Ok(Some(number.as_f64().unwrap() as i64))
        }
        Some(Value::String(text)) => text
            .trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|_| format!("The {key} field must be a whole number")),
        Some(_) => Err(format!("The {key} field must be a whole number")),
    }
}

fn bool_field(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(value)) => Ok(Some(*value)),
        Some(_) => Err(format!("The {key} field must be true or false")),
    }
}

fn opacity_field(input: &Value, key: &str) -> R<Option<f32>> {
    let value = match input.get(key) {
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Number(number)) => number.as_f64().unwrap_or(f64::NAN),
        Some(Value::String(text)) => text.trim().parse::<f64>().unwrap_or(f64::NAN),
        Some(_) => return Err(format!("The {key} field must be a number")),
    };
    if !value.is_finite() || value < 0.0 || value > 1.0 {
        return Err(format!("The {key} field must be between 0 and 1"));
    }
    Ok(Some(value as f32))
}

fn color_field(input: &Value, key: &str) -> R<Option<Rgb>> {
    let Some(text) = text_field(input, key)? else {
        return Ok(None);
    };
    let hex = text.strip_prefix('#').unwrap_or(&text);
    if hex.len() != 6 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!(
            "The {key} field must be a colour like #RRGGBB, got {text:?}"
        ));
    }
    let value = u32::from_str_radix(hex, 16).unwrap_or(0);
    Ok(Some([
        (value >> 16) as u8,
        (value >> 8) as u8,
        value as u8,
    ]))
}

fn choice_field(input: &Value, key: &str, choices: &[&str]) -> R<Option<String>> {
    let Some(text) = text_field(input, key)? else {
        return Ok(None);
    };
    if !choices.contains(&text.as_str()) {
        return Err(format!(
            "Unknown {key} {text:?}; the choices are {}",
            choices.join(", ")
        ));
    }
    Ok(Some(text))
}

/// Read the whole presentation style out of a request, one field at a time,
/// starting from the shipped defaults.
pub fn resolve_style(input: &Value) -> R<Style> {
    let mut style = Style::default();
    if let Some(value) = uint_field(input, "width")? {
        if value == 0 || value > u32::MAX as u64 {
            return Err("The width field must be between 1 and 4294967295".into());
        }
        style.width = value as u32;
    }
    if let Some(value) = uint_field(input, "height")? {
        if value == 0 || value > u32::MAX as u64 {
            return Err("The height field must be between 1 and 4294967295".into());
        }
        style.height = value as u32;
    }
    if let Some(value) = uint_field(input, "font_size")? {
        if value > u32::MAX as u64 {
            return Err("The font_size field is out of range".into());
        }
        style.font_size = value as u32;
    }
    if let Some(value) = uint_field(input, "line_spacing")? {
        if value > u32::MAX as u64 {
            return Err("The line_spacing field is out of range".into());
        }
        style.line_spacing = value as u32;
    }
    if let Some(value) = choice_field(input, "position", &["top", "middle", "bottom"])? {
        style.position = Position::parse(&value)?;
    }
    if let Some(value) = choice_field(input, "anchor", &["left", "center", "right"])? {
        style.anchor = Anchor::parse(&value)?;
    }
    if let Some(value) = uint_field(input, "margin_x")? {
        style.margin_x = clamp_u64_to_u32(value, "margin_x")?;
    }
    if let Some(value) = uint_field(input, "margin_y")? {
        style.margin_y = clamp_u64_to_u32(value, "margin_y")?;
    }
    if let Some(value) = int_field(input, "offset_x")? {
        style.offset_x = clamp_i64_to_i32(value, "offset_x")?;
    }
    if let Some(value) = int_field(input, "offset_y")? {
        style.offset_y = clamp_i64_to_i32(value, "offset_y")?;
    }
    if let Some(value) = uint_field(input, "wrap_chars")? {
        style.wrap_chars = clamp_u64_to_usize(value, "wrap_chars")?;
    }
    if let Some(value) = color_field(input, "fill_color")? {
        style.fill_color = value;
    }
    if let Some(value) = opacity_field(input, "fill_opacity")? {
        style.fill_opacity = value;
    }
    if let Some(value) = color_field(input, "edge_color")? {
        style.edge_color = value;
    }
    if let Some(value) = uint_field(input, "edge_width")? {
        style.edge_width = clamp_u64_to_u32(value, "edge_width")?;
    }
    if let Some(value) = opacity_field(input, "edge_opacity")? {
        style.edge_opacity = value;
    }
    if let Some(value) = bool_field(input, "background_box")? {
        style.background_box = value;
    }
    if let Some(value) = color_field(input, "background_color")? {
        style.background_color = value;
    }
    if let Some(value) = opacity_field(input, "background_opacity")? {
        style.background_opacity = value;
    }
    if let Some(value) = uint_field(input, "box_padding_x")? {
        style.box_padding_x = clamp_u64_to_u32(value, "box_padding_x")?;
    }
    if let Some(value) = uint_field(input, "box_padding_y")? {
        style.box_padding_y = clamp_u64_to_u32(value, "box_padding_y")?;
    }
    if let Some(value) = color_field(input, "canvas_color")? {
        style.canvas_color = value;
    }
    Ok(style)
}

fn clamp_u64_to_u32(value: u64, key: &str) -> R<u32> {
    u32::try_from(value).map_err(|_| format!("The {key} field is out of range"))
}

fn clamp_i64_to_i32(value: i64, key: &str) -> R<i32> {
    i32::try_from(value).map_err(|_| format!("The {key} field is out of range"))
}

fn clamp_u64_to_usize(value: u64, key: &str) -> R<usize> {
    usize::try_from(value).map_err(|_| format!("The {key} field is out of range"))
}

// ---------------------------------------------------------------------------
// Request validation
// ---------------------------------------------------------------------------

/// Validate one request and answer the action it names.
///
/// The request must carry only the fields its action reads; every field it
/// does carry is checked for type, range and choice before any file is read.
pub fn validate_request(input: &Value) -> R<String> {
    let action = match input.get("action") {
        None | Some(Value::Null) => "report".to_string(),
        Some(Value::String(text)) => text.trim().to_string(),
        Some(_) => return Err("The caption burn-in action must be text".into()),
    };
    if action.is_empty() {
        return Err("The caption burn-in action must be text".into());
    }
    let allowed = allowed_fields_for_action(&action)?;
    if let Some(map) = input.as_object() {
        for key in map.keys() {
            if !allowed.contains(&key.as_str()) {
                return Err(format!("Unknown caption burn-in field {key:?}"));
            }
        }
    }
    // The caption source is named by every action.
    let source = required_path(input, "source", "caption burn-in")?;
    reject_traversal(&source, "source")?;
    let _ = choice_field(input, "cea_channel", CEA_CHANNELS)?;
    if matches!(action.as_str(), "preview" | "burn" | "inject" | "decode_cea") {
        let output = required_path(input, "output", "caption burn-in")?;
        reject_traversal(&output, "output")?;
        if same_path(&source, &output) {
            return Err("The source and the output are the same file".into());
        }
    }
    if matches!(action.as_str(), "preview" | "burn") {
        if let Some(video) = path_field(input, "video")? {
            reject_traversal(&video, "video")?;
            if same_path(&source, &video) {
                return Err("The source and the video are the same file".into());
            }
        }
    }
    if matches!(action.as_str(), "inject" | "decode_cea") {
        let format = choice_field(input, "format", FORMATS)?
            .ok_or_else(|| format!("The {action} action names the output format with format"))?;
        if action == "decode_cea" && format == "mp4" {
            return Err(
                "The decode_cea action writes a caption sidecar; mp4 muxing is the inject action"
                    .into(),
            );
        }
        if let Some(video) = path_field(input, "video")? {
            reject_traversal(&video, "video")?;
        }
    }
    if action == "decode_cea" {
        // SCC and MCC are CEA captures in container clothing; a plain SRT,
        // WebVTT, ASS or TTML sidecar is not one.
        let extension = source
            .extension()
            .and_then(|value| value.to_str())
            .map(|value| value.to_ascii_lowercase())
            .unwrap_or_default();
        if SIDECAR_EXTENSIONS.contains(&extension.as_str())
            && !CEA_SOURCE_EXTENSIONS.contains(&extension.as_str())
        {
            return Err(
                "The decode_cea action decodes a CEA capture; the source is a plain sidecar"
                    .into(),
            );
        }
    }
    // Every field the request carries is type-checked even when the action
    // will not read it, so a malformed persisted value fails here instead of
    // somewhere deeper.
    let _ = resolve_style(input)?;
    for key in ["timestamp_ms", "frame"] {
        let _ = uint_field(input, key)?;
    }
    for key in ["strip_metadata", "yolo", "overwrite", "background_box"] {
        let _ = bool_field(input, key)?;
    }
    Ok(action)
}

/// Validate one persisted caption burn-in default document.
pub fn validate_saved_defaults(values: &Map<String, Value>) -> R<()> {
    let synthetic = Value::Object(values.clone());
    let _ = resolve_style(&synthetic)?;
    for key in ["timestamp_ms", "frame"] {
        let _ = uint_field(&synthetic, key)?;
    }
    for key in ["strip_metadata", "yolo", "overwrite", "background_box"] {
        let _ = bool_field(&synthetic, key)?;
    }
    if let Some(format) = text_field(&synthetic, "format")? {
        if !FORMATS.contains(&format.as_str()) {
            return Err(format!("Unknown caption format {format:?}"));
        }
    }
    if let Some(channel) = text_field(&synthetic, "cea_channel")? {
        if !CEA_CHANNELS.contains(&channel.as_str()) {
            return Err(format!("Unknown CEA channel {channel:?}"));
        }
    }
    Ok(())
}

/// Validate one persisted dotted caption burn-in setting.
pub fn validate_default_field(field: &str, value: Value) -> R<()> {
    let synthetic = json!({ field: value });
    match field {
        "width" | "height" | "font_size" | "line_spacing" | "margin_x" | "margin_y"
        | "offset_x" | "offset_y" | "wrap_chars" | "edge_width" | "box_padding_x"
        | "box_padding_y" => {
            let _ = resolve_style(&synthetic)?;
        }
        "timestamp_ms" | "frame" => {
            let _ = uint_field(&synthetic, field)?;
        }
        "fill_opacity" | "edge_opacity" | "background_opacity" => {
            let _ = opacity_field(&synthetic, field)?;
        }
        "fill_color" | "edge_color" | "background_color" | "canvas_color" => {
            let _ = color_field(&synthetic, field)?;
        }
        "position" => {
            let _ = choice_field(&synthetic, field, &["top", "middle", "bottom"])?;
        }
        "anchor" => {
            let _ = choice_field(&synthetic, field, &["left", "center", "right"])?;
        }
        "cea_channel" => {
            let _ = choice_field(&synthetic, field, CEA_CHANNELS)?;
        }
        "format" => {
            let _ = choice_field(&synthetic, field, FORMATS)?;
        }
        "action" => {
            let _ = choice_field(&synthetic, field, ACTIONS)?;
        }
        "source" | "output" | "video" => {
            let _ = text_field(&synthetic, field)?;
        }
        "background_box" | "strip_metadata" | "yolo" | "overwrite" => {
            let _ = bool_field(&synthetic, field)?;
        }
        other => return Err(format!("Unknown caption burn-in field {other:?}")),
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// CEA capture dumps
// ---------------------------------------------------------------------------

/// One captured CEA packet: the payload bytes and the stream time they
/// arrived at.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CapturedPacket {
    /// The stream time the packet arrived at, in milliseconds.
    pub timestamp_ms: u64,
    /// The CEA-708 service the packet belongs to; `1` for a CEA-608 capture.
    pub service: u8,
    /// The packet payload, byte for byte as it arrived on the stream.
    pub payload: Vec<u8>,
}

/// Parse a CEA capture dump.
///
/// One packet per line; `#` starts a comment and blank lines are skipped. A
/// CEA-608 line is `<timestamp_ms> <hex bytes>`; a CEA-708 line is
/// `<timestamp_ms> <service> <hex bytes>`. The service column is read only
/// when the request names the CEA-708 channel, so one dump file can serve
/// both standards.
pub fn parse_cea_capture(text: &str, service_column: bool) -> R<Vec<CapturedPacket>> {
    let mut packets = Vec::new();
    for (index, line) in text.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let mut parts = line.split_whitespace();
        let timestamp_ms = parts
            .next()
            .and_then(|value| value.parse::<u64>().ok())
            .ok_or_else(|| {
                format!("The capture line {} does not start with a timestamp", index + 1)
            })?;
        let service = if service_column {
            let value = parts
                .next()
                .and_then(|value| value.parse::<u8>().ok())
                .ok_or_else(|| {
                    format!(
                        "The capture line {} does not carry a service number",
                        index + 1
                    )
                })?;
            value
        } else {
            1
        };
        let hex: String = parts.collect::<Vec<_>>().concat();
        if hex.is_empty()
            || hex.len() % 2 != 0
            || !hex.chars().all(|c| c.is_ascii_hexdigit())
        {
            return Err(format!(
                "The capture line {} does not carry hex byte pairs",
                index + 1
            ));
        }
        let payload = (0..hex.len() / 2)
            .map(|offset| {
                u8::from_str_radix(&hex[offset * 2..offset * 2 + 2], 16)
                    .unwrap_or(0)
            })
            .collect();
        packets.push(CapturedPacket {
            timestamp_ms,
            service,
            payload,
        });
    }
    if packets.is_empty() {
        return Err("The capture carries no packets".into());
    }
    Ok(packets)
}

// ---------------------------------------------------------------------------
// Caption track loading
// ---------------------------------------------------------------------------

/// What a caption source turned out to be.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TrackKind {
    /// A sidecar file: SRT, WebVTT, ASS, TTML, SCC or MCC.
    Sidecar,
    /// A CEA-608 capture dump.
    Cea608,
    /// A CEA-708 capture dump.
    Cea708,
}

impl TrackKind {
    /// The kind as one setting word.
    pub fn word(self) -> &'static str {
        match self {
            TrackKind::Sidecar => "sidecar",
            TrackKind::Cea608 => "cea608",
            TrackKind::Cea708 => "cea708",
        }
    }
}

/// One caption event with playback timing and plain text.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoadedCue {
    /// The presentation time the caption appears at, in milliseconds.
    pub start_ms: u64,
    /// The presentation time the caption leaves at, in milliseconds.
    pub end_ms: u64,
    /// The caption text with every markup layer stripped.
    pub text: String,
}

/// A loaded caption track: what the source was and the cues it carries.
#[derive(Clone, Debug)]
pub struct LoadedTrack {
    /// What the source turned out to be.
    pub kind: TrackKind,
    /// The cues, in presentation order.
    pub cues: Vec<LoadedCue>,
}

impl LoadedTrack {
    /// The cues that are on screen at one presentation time, in the order
    /// they appear.
    pub fn visible_at(&self, timestamp_ms: u64) -> Vec<&LoadedCue> {
        let mut visible: Vec<&LoadedCue> = self
            .cues
            .iter()
            .filter(|cue| cue.start_ms <= timestamp_ms && timestamp_ms < cue.end_ms)
            .collect();
        visible.sort_by(|left, right| {
            left.start_ms
                .cmp(&right.start_ms)
                .then(left.end_ms.cmp(&right.end_ms))
        });
        visible
    }

    /// The whole track as plain cues, for a sidecar write.
    pub fn to_cues(&self) -> Vec<captions_engine::Cue> {
        let mut cues: Vec<captions_engine::Cue> = self
            .cues
            .iter()
            .map(|cue| captions_engine::Cue {
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                text: cue.text.clone(),
                identifier: None,
                settings: Vec::new(),
                style: None,
                actor: None,
            })
            .collect();
        captions_engine::sort_cues(&mut cues);
        cues
    }
}

/// Load a caption track from a sidecar file or a CEA capture dump.
pub fn load_track(source: &Path, cea_channel: &str) -> R<LoadedTrack> {
    let text = std::fs::read_to_string(source).map_err(|error| {
        format!("Cannot read the caption source {}: {error}", source.display())
    })?;
    let extension = source
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    if SIDECAR_EXTENSIONS.contains(&extension.as_str()) {
        let mut cues = match extension.as_str() {
            "srt" => captions_engine::parse_srt(&text)?,
            "vtt" => captions_engine::parse_vtt(&text)?,
            "ass" | "ssa" => captions_engine::parse_ass(&text)?.to_cues(),
            "ttml" | "xml" => captions_engine::parse_ttml(&text)?,
            "scc" => captions_engine::parse_scc(&text)?,
            "mcc" => captions_engine::parse_mcc(&text)?,
            _ => Vec::new(),
        };
        captions_engine::sort_cues(&mut cues);
        return Ok(LoadedTrack {
            kind: TrackKind::Sidecar,
            cues: cues
                .iter()
                .map(|cue| LoadedCue {
                    start_ms: cue.start_ms,
                    end_ms: cue.end_ms,
                    text: cue.plain_text(),
                })
                .collect(),
        });
    }
    if cea_channel == "708" {
        let packets = parse_cea_capture(&text, true)?;
        let decoded = captions_engine::decode_cea708(
            &packets
                .iter()
                .map(|packet| {
                    (
                        packet.payload.clone(),
                        packet.timestamp_ms,
                        packet.service,
                    )
                })
                .collect::<Vec<_>>(),
        );
        return Ok(LoadedTrack {
            kind: TrackKind::Cea708,
            cues: decoded
                .into_iter()
                .map(|cue| LoadedCue {
                    start_ms: cue.start_ms,
                    end_ms: cue.end_ms,
                    text: cue.text,
                })
                .collect(),
        });
    }
    let channel = match cea_channel {
        "cc1" => 1u8,
        "cc2" => 2,
        "cc3" => 3,
        "cc4" => 4,
        other => return Err(format!("Unknown CEA channel {other:?}")),
    };
    let packets = parse_cea_capture(&text, false)?;
    let decoded = captions_engine::decode_cea608(
        &packets
            .iter()
            .map(|packet| (packet.payload.clone(), packet.timestamp_ms))
            .collect::<Vec<_>>(),
        channel,
    );
    Ok(LoadedTrack {
        kind: TrackKind::Cea608,
        cues: decoded
            .into_iter()
            .map(|cue| LoadedCue {
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                text: cue.rows.join("\n"),
            })
            .collect(),
    })
}

// ---------------------------------------------------------------------------
// The picture canvas
// ---------------------------------------------------------------------------

/// An 8-bit RGB picture the caption is composited onto.
pub struct Canvas {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// The samples, row by row, left to right, three per pixel.
    pub rgb: Vec<u8>,
}

impl Canvas {
    /// A picture of the given geometry filled with one colour.
    pub fn new(width: u32, height: u32, color: Rgb) -> R<Canvas> {
        if width == 0 || height == 0 {
            return Err("A picture needs at least one row and one column".into());
        }
        let count = usize::try_from(width)
            .map_err(|_| "Picture width overflow".to_string())?
            .checked_mul(usize::try_from(height).map_err(|_| "Picture height overflow".to_string())?)
            .ok_or_else(|| "Picture byte count overflows memory accounting".to_string())?
            * 3;
        let mut rgb = vec![0u8; count];
        for pixel in rgb.chunks_exact_mut(3) {
            pixel.copy_from_slice(&color);
        }
        Ok(Canvas {
            width,
            height,
            rgb,
        })
    }

    /// A picture from a decoded video frame held as 16-bit colour planes.
    pub fn from_video_frame(frame: &color_scopes::Frame) -> R<Canvas> {
        let width = u32::try_from(frame.width).map_err(|_| "Picture width overflow".to_string())?;
        let height =
            u32::try_from(frame.height).map_err(|_| "Picture height overflow".to_string())?;
        let (red, green, blue) = frame.to_eight_bit();
        let mut rgb = Vec::with_capacity(red.len() * 3);
        for index in 0..red.len() {
            rgb.push(red[index]);
            rgb.push(green[index]);
            rgb.push(blue[index]);
        }
        Ok(Canvas {
            width,
            height,
            rgb,
        })
    }

    fn blend(&mut self, x: usize, y: usize, color: Rgb, opacity: f32) {
        let index = (y * self.width as usize + x) * 3;
        for channel in 0..3 {
            let source = color[channel] as f32;
            let destination = self.rgb[index + channel] as f32;
            self.rgb[index + channel] =
                (source * opacity + destination * (1.0 - opacity)).round().min(255.0) as u8;
        }
    }

    /// Fill one rectangle, clipped to the picture, blended at `opacity`.
    pub fn fill_rect(&mut self, x: i64, y: i64, width: u32, height: u32, color: Rgb, opacity: f32) {
        if opacity <= 0.0 || width == 0 || height == 0 {
            return;
        }
        for row in 0..height {
            let py = y + row as i64;
            if py < 0 || py >= self.height as i64 {
                continue;
            }
            for column in 0..width {
                let px = x + column as i64;
                if px < 0 || px >= self.width as i64 {
                    continue;
                }
                self.blend(px as usize, py as usize, color, opacity);
            }
        }
    }

    /// Draw one glyph at one scale, blended at `opacity`.
    pub fn draw_glyph(
        &mut self,
        glyph: &Glyph,
        x: i64,
        y: i64,
        scale: u32,
        color: Rgb,
        opacity: f32,
    ) {
        let scale = scale as i64;
        match &glyph.coverage {
            GlyphCoverage::Bitmap {
                width,
                height,
                data,
            } => {
                for row in 0..*height {
                    for column in 0..*width {
                        let coverage = data[(row * width + column) as usize];
                        if coverage <= 0.0 {
                            continue;
                        }
                        let alpha = (opacity * coverage as f32).clamp(0.0, 1.0);
                        self.fill_rect(
                            x + column as i64 * scale,
                            y + row as i64 * scale,
                            scale as u32,
                            scale as u32,
                            color,
                            alpha,
                        );
                    }
                }
            }
            GlyphCoverage::Distance {
                width,
                height,
                data,
                spread,
            } => {
                let spread = if *spread > 0.0 { *spread } else { 1.0 };
                for row in 0..*height {
                    for column in 0..*width {
                        let distance = data[(row * width + column) as usize];
                        let coverage = ((distance / spread) + 0.5).clamp(0.0, 1.0) as f32;
                        if coverage <= 0.0 {
                            continue;
                        }
                        let alpha = (opacity * coverage).clamp(0.0, 1.0);
                        self.fill_rect(
                            x + column as i64 * scale,
                            y + row as i64 * scale,
                            scale as u32,
                            scale as u32,
                            color,
                            alpha,
                        );
                    }
                }
            }
        }
    }

    /// Draw the open box a character without a glyph is shown as.
    fn draw_missing_glyph(&mut self, x: i64, y: i64, scale: u32, color: Rgb, opacity: f32) {
        let scale = scale as i64;
        let width = 5 * scale;
        let height = CELL_ROWS as i64 * scale;
        let thickness = scale.max(1);
        self.fill_rect(x, y, width as u32, thickness as u32, color, opacity);
        self.fill_rect(
            x,
            y + height - thickness,
            width as u32,
            thickness as u32,
            color,
            opacity,
        );
        self.fill_rect(x, y, thickness as u32, height as u32, color, opacity);
        self.fill_rect(
            x + width - thickness,
            y,
            thickness as u32,
            height as u32,
            color,
            opacity,
        );
    }

    /// The picture as a P6 binary PPM document.
    pub fn to_ppm(&self) -> Vec<u8> {
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height)
            .into_bytes();
        out.extend_from_slice(&self.rgb);
        out
    }
}

// ---------------------------------------------------------------------------
// Lettering, wrapping and layout
// ---------------------------------------------------------------------------

/// The product's built-in lettering, loaded once per process.
fn font() -> &'static Font {
    static FONT: OnceLock<Font> = OnceLock::new();
    FONT.get_or_init(|| {
        lettering::FontBook::new()
            .font("default")
            .cloned()
            .unwrap_or_default()
    })
}

/// The glyph one character stands for, or `None` when the face carries no
/// letter for it.
fn glyph_for(ch: char) -> Option<&'static Glyph> {
    let font = font();
    font.glyphs
        .get(&ch)
        .or_else(|| font.glyphs.get(&ch.to_ascii_uppercase()))
}

/// The advance width one character takes at one scale, in pixels.
fn char_width(ch: char, scale: u32) -> u32 {
    let advance = glyph_for(ch)
        .map(|glyph| glyph.advance)
        .unwrap_or(CELL_ADVANCE);
    (advance * f64::from(scale)).round().max(1.0) as u32
}

/// The measured width of one line at one scale, in pixels.
fn measure_line(line: &str, scale: u32) -> u32 {
    line.chars().map(|ch| char_width(ch, scale)).sum()
}

/// Wrap caption text into display lines.
///
/// Explicit line breaks are honoured. With `wrap_chars` above zero the text
/// breaks at that many characters per line; at zero the break falls where
/// the measured text meets the usable picture width. A word wider than the
/// usable width breaks at character boundaries.
fn wrap_text(text: &str, usable: u32, wrap_chars: usize, scale: u32) -> Vec<String> {
    let mut lines: Vec<String> = Vec::new();
    for paragraph in text.split('\n') {
        let paragraph = paragraph.trim_end_matches('\r');
        if wrap_chars > 0 {
            let characters: Vec<char> = paragraph.chars().collect();
            if characters.is_empty() {
                lines.push(String::new());
                continue;
            }
            for chunk in characters.chunks(wrap_chars.max(1)) {
                lines.push(chunk.iter().collect());
            }
            continue;
        }
        if paragraph.trim().is_empty() {
            lines.push(String::new());
            continue;
        }
        let space_width = char_width(' ', scale);
        let mut current = String::new();
        let mut current_width = 0u32;
        for word in paragraph.split_whitespace() {
            let word_width = measure_line(word, scale);
            let needed = if current.is_empty() {
                word_width
            } else {
                current_width + space_width + word_width
            };
            if needed <= usable {
                if !current.is_empty() {
                    current.push(' ');
                }
                current.push_str(word);
                current_width = needed;
                continue;
            }
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            // The word does not fit an empty line: break it at character
            // boundaries so no line runs wider than the picture allows.
            let mut run = String::new();
            let mut run_width = 0u32;
            for ch in word.chars() {
                let width = char_width(ch, scale);
                if !run.is_empty() && run_width + width > usable {
                    lines.push(std::mem::take(&mut run));
                    run_width = 0;
                }
                run.push(ch);
                run_width += width;
            }
            current = run;
            current_width = run_width;
        }
        if !current.is_empty() {
            lines.push(current);
        }
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// One laid-out caption block: its lines and where they land on the picture.
#[derive(Clone, Debug)]
pub struct BlockLayout {
    /// The display lines of the block.
    pub lines: Vec<String>,
    /// The block width in pixels.
    pub width: u32,
    /// The block height in pixels.
    pub height: u32,
    /// The block origin in pixels.
    pub x: i64,
    /// The block origin in pixels.
    pub y: i64,
}

/// Lay one or more caption texts out as a stack of blocks on a picture.
///
/// The stack is anchored by position, horizontal alignment, margins and the
/// fine offsets; a block that fits the picture is kept fully on it, and a
/// stack wider or taller than the picture is allowed to run off the edge it
/// cannot fit.
pub fn layout_blocks(style: &Style, canvas_width: u32, canvas_height: u32, texts: &[String]) -> Vec<BlockLayout> {
    let scale = style.glyph_scale();
    let cell = CELL_ROWS * scale;
    let usable = style.usable_width(canvas_width);
    let mut blocks: Vec<BlockLayout> = texts
        .iter()
        .map(|text| {
            let lines = wrap_text(text, usable, style.wrap_chars, scale);
            let width = lines.iter().map(|line| measure_line(line, scale)).max().unwrap_or(0);
            let height = lines.len() as u32 * cell
                + lines.len().saturating_sub(1) as u32 * style.line_spacing;
            BlockLayout {
                lines,
                width,
                height,
                x: 0,
                y: 0,
            }
        })
        .collect();
    let gap = style.line_spacing;
    let stack_height: u32 = blocks
        .iter()
        .map(|block| block.height)
        .sum::<u32>()
        .saturating_add(gap.saturating_mul(blocks.len().saturating_sub(1) as u32));
    let stack_width: u32 = blocks.iter().map(|block| block.width).max().unwrap_or(0);
    let base_x = match style.anchor {
        Anchor::Left => i64::from(style.margin_x),
        Anchor::Center => i64::from(canvas_width.saturating_sub(stack_width) / 2),
        Anchor::Right => i64::from(canvas_width.saturating_sub(style.margin_x.saturating_add(stack_width))),
    } + i64::from(style.offset_x);
    let base_y = match style.position {
        Position::Top => i64::from(style.margin_y),
        Position::Middle => i64::from(canvas_height.saturating_sub(stack_height) / 2),
        Position::Bottom => i64::from(
            canvas_height.saturating_sub(style.margin_y.saturating_add(stack_height)),
        ),
    } + i64::from(style.offset_y);
    let clamp_x = clamp_placement(base_x, stack_width, canvas_width);
    let clamp_y = clamp_placement(base_y, stack_height, canvas_height);
    let mut cursor_y = clamp_y;
    for block in blocks.iter_mut() {
        let inset = match style.anchor {
            Anchor::Left => 0i64,
            Anchor::Center => i64::from(stack_width.saturating_sub(block.width) / 2),
            Anchor::Right => i64::from(stack_width.saturating_sub(block.width)),
        };
        block.x = clamp_x + inset;
        block.y = cursor_y;
        cursor_y += i64::from(block.height) + i64::from(gap);
    }
    blocks
}

/// Keep an anchored placement on the picture when it fits, and keep the
/// anchored edge reachable when it does not.
fn clamp_placement(value: i64, span: u32, extent: u32) -> i64 {
    let extent = i64::from(extent);
    let span = i64::from(span);
    if span <= extent {
        value.clamp(0, extent - span)
    } else {
        value.clamp(extent - span, 0)
    }
}

/// The measured result of compositing caption blocks onto a picture.
#[derive(Clone, Debug, Default)]
pub struct RenderReport {
    /// The number of display lines drawn.
    pub lines: usize,
    /// The number of glyphs drawn.
    pub glyphs: usize,
    /// The laid-out blocks.
    pub blocks: Vec<BlockLayout>,
}

/// Composite the visible caption texts onto a picture.
pub fn render_cues(canvas: &mut Canvas, style: &Style, cues: &[&LoadedCue]) -> R<RenderReport> {
    let texts: Vec<String> = cues.iter().map(|cue| cue.text.clone()).collect();
    let blocks = layout_blocks(style, canvas.width, canvas.height, &texts);
    let scale = style.glyph_scale();
    let cell = CELL_ROWS * scale;
    let mut report = RenderReport::default();
    // The boxes go down first so no letter is covered by a box of its own
    // block; the lettering is then drawn block by block, outline first.
    if style.background_box && (style.background_opacity > 0.0) {
        for block in &blocks {
            let x = block.x - i64::from(style.box_padding_x);
            let y = block.y - i64::from(style.box_padding_y);
            let width = block.width.saturating_add(style.box_padding_x.saturating_mul(2));
            let height = block.height.saturating_add(style.box_padding_y.saturating_mul(2));
            canvas.fill_rect(x, y, width.max(1), height.max(1), style.background_color, style.background_opacity);
        }
    }
    for block in &blocks {
        report.lines += block.lines.len();
        for (index, line) in block.lines.iter().enumerate() {
            let line_width = measure_line(line, scale);
            let line_x = match style.anchor {
                Anchor::Left => block.x,
                Anchor::Center => block.x + i64::from(block.width.saturating_sub(line_width) / 2),
                Anchor::Right => block.x + i64::from(block.width.saturating_sub(line_width)),
            };
            let line_y = block.y + index as i64 * (i64::from(cell) + i64::from(style.line_spacing));
            let mut pen = line_x;
            for ch in line.chars() {
                let glyph = glyph_for(ch);
                let advance = char_width(ch, scale);
                if style.edge_width > 0 && style.edge_opacity > 0.0 {
                    let edge = i64::from(style.edge_width);
                    for dy in -edge..=edge {
                        for dx in -edge..=edge {
                            if dx == 0 && dy == 0 {
                                continue;
                            }
                            match glyph {
                                Some(glyph) => canvas.draw_glyph(glyph, pen + dx, line_y + dy, scale, style.edge_color, style.edge_opacity),
                                None => canvas.draw_missing_glyph(pen + dx, line_y + dy, scale, style.edge_color, style.edge_opacity),
                            }
                        }
                    }
                }
                if style.fill_opacity > 0.0 {
                    match glyph {
                        Some(glyph) => canvas.draw_glyph(glyph, pen, line_y, scale, style.fill_color, style.fill_opacity),
                        None => canvas.draw_missing_glyph(pen, line_y, scale, style.fill_color, style.fill_opacity),
                    }
                    report.glyphs += 1;
                }
                pen += i64::from(advance);
            }
        }
    }
    report.blocks = blocks;
    Ok(report)
}

// ---------------------------------------------------------------------------
// Video pictures
// ---------------------------------------------------------------------------

/// Decode one video picture through the registered video runtime.
fn decode_video(path: &Path, selection: VideoSelection) -> R<color_scopes::VideoSourceFrame> {
    let decoder = color_scopes::VIDEO_DECODER
        .get()
        .ok_or("Video burn-in requires the video runtime")?;
    decoder(path, selection, true)
}

/// The presentation timestamps of every picture of a video, in the order
/// the pictures are shown.
fn presentation_timestamps_ms(path: &Path) -> R<Vec<u64>> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The video carries no picture track")?;
    if video.sample_durations.is_empty() {
        return Ok(Vec::new());
    }
    let timescale = f64::from(video.timescale.max(1));
    let mut tick = 0f64;
    let mut order: Vec<(f64, usize)> = video
        .sample_durations
        .iter()
        .enumerate()
        .map(|(index, &duration)| {
            let pts = tick + f64::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            tick += f64::from(duration);
            (pts, index)
        })
        .collect();
    order.sort_by(|left, right| left.0.partial_cmp(&right.0).unwrap_or(Ordering::Equal));
    Ok(order
        .iter()
        .map(|(pts, _)| (pts * 1000.0 / timescale).round().max(0.0) as u64)
        .collect())
}

/// Burn the caption into every picture of a video and write the movie.
///
/// The movie writer is the product's own picture renderer, registered by the
/// command line front end; it hands over the pictures in display order, and
/// the caption of each picture is the caption that is on screen at its
/// presentation time.
fn burn_movie(
    source: &Path,
    out: &mut std::fs::File,
    style: &Style,
    track: &LoadedTrack,
    yolo: bool,
    cancelled: &dyn Fn() -> bool,
) -> R<usize> {
    let writer = *crate::color_scopes::MOVIE_WRITER
        .get()
        .ok_or("Video burn-in requires the movie runtime")?;
    let timestamps = presentation_timestamps_ms(source)?;
    let counter = std::cell::Cell::new(0usize);
    let mut written = 0usize;
    writer(source, out, false, cancelled, &mut |picture| {
        let index = counter.get();
        counter.set(index + 1);
        let timestamp_ms = timestamps.get(index).copied().unwrap_or(0);
        let visible = track.visible_at(timestamp_ms);
        let mut canvas = Canvas::from_video_frame(&picture)?;
        let _lease = reserve_budget(canvas.rgb.len() as u64 * 4, "caption burn-in picture", yolo)?;
        let _report = render_cues(&mut canvas, style, &visible)?;
        let mut argb = Vec::with_capacity(canvas.rgb.len() / 3);
        for pixel in canvas.rgb.chunks_exact(3) {
            argb.push(
                (u32::from(pixel[0]) << 16) | (u32::from(pixel[1]) << 8) | u32::from(pixel[2]),
            );
        }
        written += 1;
        Ok(crate::snapshot_png::encode(
            canvas.width as usize,
            canvas.height as usize,
            &argb,
            &[],
        ))
    })
}

// ---------------------------------------------------------------------------
// Resource budget
// ---------------------------------------------------------------------------

/// One reservation against the resident memory ledger, released on drop.
struct BudgetLease(String);

impl Drop for BudgetLease {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            let _ = memory_budget::unload_shared(&self.0);
        }
    }
}

/// True when the request or the resource mode lifts the software budget cap.
fn budget_unbounded(yolo: bool) -> bool {
    yolo || memory_budget::shared_config().mode.is_yolo()
}

/// Reserve `bytes` of resident memory for one lease unless the budget is
/// lifted by the request or by the resource mode.
fn reserve_budget(bytes: u64, what: &str, yolo: bool) -> R<BudgetLease> {
    if bytes == 0 || budget_unbounded(yolo) {
        return Ok(BudgetLease(String::new()));
    }
    static LEASE_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let id = LEASE_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let name = format!("caption_burn_in:{id}");
    let fresh = memory_budget::measure();
    {
        let mut ledger = memory_budget::shared_ledger()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        ledger.refresh_host_capacity(fresh);
        if bytes > 0 {
            ledger
                .load(&name, bytes, 0)
                .map(|_| ())
                .map_err(|failure| {
                    format!(
                        "Caption burn-in needs {bytes} bytes of resident memory for {what} and the memory budget allows {}",
                        failure.ceiling
                    )
                })?;
            ledger.pin(&name);
        }
    }
    Ok(BudgetLease(name))
}

// ---------------------------------------------------------------------------
// Output safety
// ---------------------------------------------------------------------------

/// True when two paths name the same file.
fn same_path(left: &Path, right: &Path) -> bool {
    let canonical = |path: &Path| std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    if canonical(left) == canonical(right) {
        return true;
    }
    let parent_of = |path: &Path| {
        path.parent()
            .map(|parent| canonical(parent).join(path.file_name().unwrap_or_default()))
            .unwrap_or_else(|| canonical(path))
    };
    parent_of(left) == parent_of(right)
}

/// Refuse a `..` component in a path the operation was handed.
fn reject_traversal(path: &Path, key: &str) -> R<()> {
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(format!(
            "The {key} path carries a '..' component: {}",
            path.display()
        ));
    }
    Ok(())
}

/// Refuse an existing or symlinked destination unless overwriting is allowed.
fn refuse_existing(path: &Path, key: &str, overwrite: bool) -> R<()> {
    match std::fs::symlink_metadata(path) {
        Ok(metadata) => {
            if metadata.file_type().is_symlink() {
                return Err(format!(
                    "The {key} {} is a symlink and cannot be overwritten",
                    path.display()
                ));
            }
            if !overwrite {
                return Err(format!(
                    "The {key} {} already exists; set overwrite to replace it",
                    path.display()
                ));
            }
            Ok(())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!("Cannot inspect {}: {error}", path.display())),
    }
}

/// Write bytes through a staged file, publish it, and prove the result.
///
/// The bytes land in a uniquely named temporary file beside the destination
/// and are published with a hard link, so the destination appears finished
/// or not at all. An existing destination is removed first only when
/// overwriting is allowed.
fn staged_write(path: &Path, bytes: &[u8], key: &str, overwrite: bool) -> R<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|error| format!("Cannot stage {key}: {error}"))?;
    let temporary = path.with_file_name(format!(
        ".caption-burn-in-{:032x}.part",
        u128::from_ne_bytes(nonce)
    ));
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("Cannot stage {key} at {}: {error}", path.display()))?;
    let publish = (|| -> R<()> {
        file.write_all(bytes)
            .map_err(|error| format!("Cannot write {key} at {}: {error}", path.display()))?;
        file.sync_all()
            .map_err(|error| format!("Cannot sync {key} at {}: {error}", path.display()))?;
        Ok(())
    })();
    if let Err(error) = publish {
        drop(file);
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    drop(file);
    if overwrite {
        match std::fs::symlink_metadata(path) {
            Ok(_) => std::fs::remove_file(path)
                .map_err(|error| format!("Cannot replace {}: {error}", path.display()))?,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                let _ = std::fs::remove_file(&temporary);
                return Err(format!("Cannot inspect {}: {error}", path.display()));
            }
        }
    }
    std::fs::hard_link(&temporary, path).map_err(|error| {
        let _ = std::fs::remove_file(&temporary);
        format!("Cannot publish {key} at {}: {error}", path.display())
    })?;
    let _ = std::fs::remove_file(&temporary);
    let written = std::fs::metadata(path)
        .map_err(|error| format!("Cannot verify {key} at {}: {error}", path.display()))?
        .len();
    if written != bytes.len() as u64 {
        return Err(format!(
            "The {key} {} holds {written} bytes and {} were written",
            path.display(),
            bytes.len()
        ));
    }
    Ok(written)
}

/// The SHA-256 of one file, as hex.
fn sha256_file(path: &Path) -> R<String> {
    let bytes =
        std::fs::read(path).map_err(|error| format!("Cannot read {}: {error}", path.display()))?;
    let digest = Sha256::digest(&bytes);
    let mut text = String::with_capacity(digest.len() * 2);
    for byte in digest {
        text.push_str(&format!("{byte:02x}"));
    }
    Ok(text)
}

// ---------------------------------------------------------------------------
// Sidecar and container writing
// ---------------------------------------------------------------------------

/// Write one caption track as a sidecar in the named format.
fn write_sidecar(
    track: &LoadedTrack,
    source: &Path,
    output: &Path,
    format: &str,
    strip_metadata: bool,
    overwrite: bool,
) -> R<()> {
    let cues = track.to_cues();
    let bytes = match format {
        "srt" => captions_engine::write_srt(&cues).into_bytes(),
        "vtt" => captions_engine::write_vtt(&cues).into_bytes(),
        "ttml" => captions_engine::write_ttml(&cues).into_bytes(),
        "ass" => {
            if strip_metadata {
                stripped_ass(&cues).into_bytes()
            } else if matches!(
                source
                    .extension()
                    .and_then(|value| value.to_str())
                    .map(|value| value.to_ascii_lowercase())
                    .unwrap_or_default()
                    .as_str(),
                "ass" | "ssa"
            ) {
                // The full-fidelity road keeps the source document's header
                // sections exactly as they were written.
                let text = std::fs::read_to_string(source)
                    .map_err(|error| format!("Cannot read {}: {error}", source.display()))?;
                captions_engine::parse_ass(&text)?.write().into_bytes()
            } else {
                stripped_ass(&cues).into_bytes()
            }
        }
        other => return Err(format!("Unknown caption format {other:?}")),
    };
    staged_write(output, &bytes, "caption sidecar", overwrite)?;
    Ok(())
}

/// Build a caption-only ASS document: the events and nothing else, so no
/// authoring string rides into the output.
fn stripped_ass(cues: &[captions_engine::Cue]) -> String {
    let mut out = String::from("[Events]\nFormat: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n");
    for cue in cues {
        let text = captions_engine::escape_ass_text(&cue.text).replace('\n', "\\N");
        out.push_str(&format!(
            "Dialogue: 0,{},{},Captions,,0,0,0,,{}\n",
            captions_engine::format_ass_time(cue.start_ms),
            captions_engine::format_ass_time(cue.end_ms),
            text
        ));
    }
    out
}

/// The outcome of one muxing run, measured from the written file.
#[derive(Clone, Debug, Default)]
struct InjectReport {
    video_samples: usize,
    audio_tracks: usize,
    audio_samples: usize,
    audio_skipped: usize,
    subtitle_samples: usize,
    picture_rate: Option<(u32, u32)>,
}

/// Mux a caption track into an MP4, carrying the video and audio of a
/// recording through unchanged.
///
/// The container carries playback-only metadata: no encoder string, no tool
/// name and no host identity ride into the file. The geometry and the
/// picture rate come from the recording when one is named; a caption-only
/// file carries the caption track and no raster at all.
fn inject_mp4(
    track: &LoadedTrack,
    video: Option<&Path>,
    output: &Path,
    style: &Style,
    yolo: bool,
) -> R<InjectReport> {
    let mut report = InjectReport::default();
    let mut width = style.width.max(1);
    let mut height = style.height.max(1);
    let mut rate = (30u32, 1u32);
    let mut source_tracks: Option<Vec<crate::media_pipeline::mp4::Mp4Track>> = None;
    if let Some(video_path) = video {
        let tracks = crate::media_pipeline::mp4::read_tracks(video_path)?;
        let video_track = tracks
            .iter()
            .find(|candidate| candidate.is_video())
            .ok_or("The video carries no picture track")?;
        width = video_track.width.max(1);
        height = video_track.height.max(1);
        // The most frequent sample duration is the picture period; a track
        // whose pictures do not all last the same time keeps its modal
        // duration, and the sample table carries the truth either way.
        if let Some(duration) = modal_sample_duration(video_track) {
            rate = (video_track.timescale.max(1), duration.max(1));
        }
        source_tracks = Some(tracks);
    }
    let fps = (f64::from(rate.0) / f64::from(rate.1)).round().max(1.0) as u32;
    let tags = crate::media_pipeline::MediaTags::default();
    // A caption-only file carries the caption track and nothing else: an
    // empty video trak would be an artifact, not content, so the writer is
    // given no raster to model.
    let (raster_width, raster_height) = if source_tracks.is_some() {
        (width, height)
    } else {
        (0, 0)
    };
    let mut writer = crate::media_pipeline::mp4::Mp4Writer::create_exclusive(
        output,
        raster_width,
        raster_height,
        fps,
        &tags,
        &[],
    )?;
    let _ = writer.set_picture_rate(rate.0, rate.1);
    if let Some(tracks) = &source_tracks {
        if let Some(video_track) = tracks.iter().find(|candidate| candidate.is_video()) {
            match video_track.codec.as_str() {
                "avc1" | "avc3" => writer.set_video_config(video_track.avcc_record.clone()),
                "hvc1" | "hev1" => {
                    writer.set_video_codec(*b"hvc1", *b"hvcC", video_track.avcc_record.clone())
                }
                other => {
                    return Err(format!(
                        "The video codec {other} cannot ride through the caption mux"
                    ))
                }
            }
            if let Some((primaries, transfer, matrix, full_range)) = video_track.color_description
            {
                let _ =
                    writer.set_color_info(primaries, transfer, matrix, full_range.unwrap_or(true));
            }
        }
        for audio_track in tracks.iter().filter(|candidate| candidate.is_audio()) {
            match audio_track.codec.as_str() {
                "mp4a" => {
                    let config = audio_track.aac_config();
                    if config.len() < 2 {
                        report.audio_skipped += 1;
                        continue;
                    }
                    let spec = crate::media_pipeline::mp4::AudioTrackSpec::aac(
                        "Audio",
                        audio_track.language,
                        audio_track.sample_rate.max(1),
                        audio_track.channels.max(1),
                        [config[0], config[1]],
                    );
                    let index = writer.add_audio(spec);
                    writer.set_audio_frame_samples(index, 1024);
                    report.audio_tracks += 1;
                    let mut file = std::fs::File::open(video.unwrap_or(output))
                        .map_err(|error| format!("Cannot read video: {error}"))?;
                    for sample in 0..audio_track.sizes.len() {
                        let bytes = crate::media_pipeline::mp4::read_sample(
                            &mut file,
                            audio_track,
                            sample,
                        )?;
                        let _lease =
                            reserve_budget(bytes.len() as u64 * 2, "caption mux sample", yolo)?;
                        writer.write_audio_sample(index, &bytes)?;
                        report.audio_samples += 1;
                    }
                }
                "ac-3" => {
                    let spec = crate::media_pipeline::mp4::AudioTrackSpec::ac3(
                        "Audio",
                        audio_track.language,
                        audio_track.sample_rate.max(1),
                        audio_track.channels.max(1),
                    );
                    let index = writer.add_audio(spec);
                    writer.set_audio_frame_samples(index, 1536);
                    report.audio_tracks += 1;
                    let mut file = std::fs::File::open(video.unwrap_or(output))
                        .map_err(|error| format!("Cannot read video: {error}"))?;
                    for sample in 0..audio_track.sizes.len() {
                        let bytes = crate::media_pipeline::mp4::read_sample(
                            &mut file,
                            audio_track,
                            sample,
                        )?;
                        let _lease =
                            reserve_budget(bytes.len() as u64 * 2, "caption mux sample", yolo)?;
                        writer.write_audio_sample(index, &bytes)?;
                        report.audio_samples += 1;
                    }
                }
                _ => report.audio_skipped += 1,
            }
        }
    }
    // The caption track itself: one timed-text record per cue.
    let subtitle = writer.add_text_subtitle(crate::media_pipeline::mp4::SubtitleTrackSpec {
        name: "Captions".to_string(),
        language_iso639_2: *b"und",
        width,
        height,
        palette_yuv: [0u8; 64],
        enabled: true,
    });
    let mut cues = track.to_cues();
    cues.sort_by(|left, right| left.start_ms.cmp(&right.start_ms));
    for cue in &cues {
        let text = cue.text.as_bytes();
        let length = u16::try_from(text.len()).map_err(|_| {
            format!(
                "The caption line at {} ms is wider than the timed-text record carries",
                cue.start_ms
            )
        })?;
        let mut sample = Vec::with_capacity(2 + text.len());
        sample.extend_from_slice(&length.to_be_bytes());
        sample.extend_from_slice(text);
        let duration = cue.end_ms.saturating_sub(cue.start_ms).max(1);
        writer.write_subtitle_sample(subtitle, cue.start_ms, duration, &sample)?;
        report.subtitle_samples += 1;
    }
    // The recorded pictures, copied sample for sample.
    if let (Some(tracks), Some(video_path)) = (&source_tracks, video) {
        if let Some(video_track) = tracks.iter().find(|candidate| candidate.is_video()) {
            let mut file = std::fs::File::open(video_path)
                .map_err(|error| format!("Cannot read video: {error}"))?;
            for sample in 0..video_track.sizes.len() {
                let bytes =
                    crate::media_pipeline::mp4::read_sample(&mut file, video_track, sample)?;
                let _lease = reserve_budget(bytes.len() as u64 * 2, "caption mux sample", yolo)?;
                let keyframe = video_track
                    .sync_samples
                    .iter()
                    .any(|sync| *sync as usize == sample + 1);
                let offset = video_track.composition_offset_frames(sample);
                writer.write_video_sample_at(&bytes, keyframe, offset)?;
                report.video_samples += 1;
            }
        }
    }
    writer.finish()?;
    report.picture_rate = Some(rate);
    Ok(report)
}

/// The most frequent sample duration of a track, when one stands out.
fn modal_sample_duration(track: &crate::media_pipeline::mp4::Mp4Track) -> Option<u32> {
    let mut counts: std::collections::BTreeMap<u32, usize> = std::collections::BTreeMap::new();
    for &duration in &track.sample_durations {
        *counts.entry(duration).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by(|left, right| left.1.cmp(&right.1).then(left.0.cmp(&right.0)))
        .map(|(duration, _)| duration)
}

// ---------------------------------------------------------------------------
// The operation
// ---------------------------------------------------------------------------

/// One caption cue as a report entry.
fn cue_json(cue: &LoadedCue) -> Value {
    json!({
        "start_ms": cue.start_ms,
        "end_ms": cue.end_ms,
        "text": cue.text,
    })
}

/// Inspect a caption track and the style it would be drawn with.
fn report_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let style = resolve_style(input)?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let track = load_track(&source, &channel)?;
    let timestamp_ms = uint_field(input, "timestamp_ms")?.unwrap_or(0);
    let visible = track.visible_at(timestamp_ms);
    let texts: Vec<String> = visible.iter().map(|cue| cue.text.clone()).collect();
    let canvas_width = style.width;
    let canvas_height = style.height;
    let blocks = layout_blocks(&style, canvas_width, canvas_height, &texts);
    let layout: Vec<Value> = blocks
        .iter()
        .map(|block| {
            json!({
                "lines": block.lines,
                "width": block.width,
                "height": block.height,
                "x": block.x,
                "y": block.y,
            })
        })
        .collect();
    let first = track.cues.first();
    let last = track.cues.last();
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "report",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "cea_channel": channel,
        "timestamp_ms": timestamp_ms,
        "cue_count": track.cues.len(),
        "first_cue_ms": first.map(|cue| cue.start_ms),
        "last_cue_ms": last.map(|cue| cue.end_ms),
        "cues": track.cues.iter().map(cue_json).collect::<Vec<_>>(),
        "visible": visible.iter().map(|cue| cue_json(cue)).collect::<Vec<_>>(),
        "style": style.to_json(),
        "layout": {
            "canvas_width": canvas_width,
            "canvas_height": canvas_height,
            "glyph_scale": style.glyph_scale(),
            "blocks": layout,
        },
    }))
}

/// The canvas and the visible cues one rendering action works with.
struct Rendered<'a> {
    canvas: Canvas,
    report: RenderReport,
    visible: Vec<&'a LoadedCue>,
    from_video: bool,
    video_frame: Option<usize>,
    video_timestamp_ms: Option<u64>,
}

/// Build the picture one rendering action composites onto.
fn build_canvas<'a>(
    input: &Value,
    style: &Style,
    track: &'a LoadedTrack,
    timestamp_ms: u64,
) -> R<Rendered<'a>> {
    let video = path_field(input, "video")?;
    let mut from_video = false;
    let mut video_frame = None;
    let mut video_timestamp_ms = None;
    let mut canvas = if let Some(video_path) = &video {
        let selection = match uint_field(input, "frame")? {
            Some(frame) => VideoSelection::Frame(clamp_u64_to_usize(frame, "frame")?),
            None => VideoSelection::TimestampNs(timestamp_ms.saturating_mul(1_000_000)),
        };
        let decoded = decode_video(video_path, selection)?;
        video_frame = Some(decoded.selected_frame);
        video_timestamp_ms = Some(decoded.timestamp_ms);
        from_video = true;
        Canvas::from_video_frame(&decoded.frame)?
    } else {
        Canvas::new(style.width, style.height, style.canvas_color)?
    };
    let visible = track.visible_at(timestamp_ms);
    let report = render_cues(&mut canvas, style, &visible)?;
    Ok(Rendered {
        canvas,
        report,
        visible,
        from_video,
        video_frame,
        video_timestamp_ms,
    })
}

/// Render one still picture with the caption burned in.
fn preview_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let output = required_path(input, "output", "caption burn-in")?;
    let style = resolve_style(input)?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let track = load_track(&source, &channel)?;
    let timestamp_ms = uint_field(input, "timestamp_ms")?.unwrap_or(0);
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    refuse_existing(&output, "output", overwrite)?;
    let rendered = build_canvas(input, &style, &track, timestamp_ms)?;
    let _lease = reserve_budget(rendered.canvas.rgb.len() as u64 * 4, "caption picture", yolo)?;
    let bytes = rendered.canvas.to_ppm();
    let written = staged_write(&output, &bytes, "caption picture", overwrite)?;
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "preview",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "output": output.display().to_string(),
        "output_format": "ppm",
        "picture_source": if rendered.from_video { "video" } else { "canvas" },
        "width": rendered.canvas.width,
        "height": rendered.canvas.height,
        "timestamp_ms": timestamp_ms,
        "video": path_field(input, "video")?.map(|path| path.display().to_string()),
        "video_frame": rendered.video_frame,
        "video_timestamp_ms": rendered.video_timestamp_ms,
        "cue_count": track.cues.len(),
        "visible": rendered.visible.iter().map(|cue| cue_json(cue)).collect::<Vec<_>>(),
        "lines": rendered.report.lines,
        "glyphs": rendered.report.glyphs,
        "blocks": rendered.report.blocks.len(),
        "bytes": written,
        "sha256": sha256_file(&output)?,
        "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
    }))
}

/// Burn the caption into video pictures and write a picture or a movie.
fn burn_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let output = required_path(input, "output", "caption burn-in")?;
    let style = resolve_style(input)?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let track = load_track(&source, &channel)?;
    let timestamp_ms = uint_field(input, "timestamp_ms")?.unwrap_or(0);
    let _ = uint_field(input, "frame")?;
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    let video = path_field(input, "video")?;
    refuse_existing(&output, "output", overwrite)?;
    let extension = output
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    let movie = matches!(extension.as_str(), "mov" | "mp4" | "qt");
    if movie {
        let video_path = video.as_ref().ok_or_else(|| {
            "The burn action writes a movie; the video names the recording to burn into".to_string()
        })?;
        if same_path(video_path, &output) {
            return Err("The video and the output are the same file".into());
        }
        // The movie road stages through a temporary file so a failed render
        // never leaves a half-written movie at the destination.
        let staged = output.with_file_name(format!(
            ".caption-burn-in-movie-{}.part",
            std::process::id()
        ));
        let mut staged_file = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&staged)
            .map_err(|error| format!("Cannot stage {}: {error}", staged.display()))?;
        let _lease = reserve_budget(
            u64::from(style.width)
                .saturating_mul(u64::from(style.height))
                .saturating_mul(12),
            "caption movie",
            yolo,
        )?;
        let render = burn_movie(video_path, &mut staged_file, &style, &track, yolo, &|| false);
        match render {
            Ok(frames) => {
                drop(staged_file);
                if overwrite {
                    match std::fs::symlink_metadata(&output) {
                        Ok(_) => std::fs::remove_file(&output).map_err(|error| {
                            let _ = std::fs::remove_file(&staged);
                            format!("Cannot replace {}: {error}", output.display())
                        })?,
                        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                        Err(error) => {
                            let _ = std::fs::remove_file(&staged);
                            return Err(format!(
                                "Cannot inspect {}: {error}",
                                output.display()
                            ));
                        }
                    }
                }
                std::fs::hard_link(&staged, &output).map_err(|error| {
                    let _ = std::fs::remove_file(&staged);
                    format!("Cannot publish {}: {error}", output.display())
                })?;
                let _ = std::fs::remove_file(&staged);
                let written = std::fs::metadata(&output)
                    .map_err(|error| format!("Cannot verify {}: {error}", output.display()))?
                    .len();
                return Ok(json!({
                    "operation": "caption_burn_in",
                    "action": "burn",
                    "source": source.display().to_string(),
                    "source_kind": track.kind.word(),
                    "video": video_path.display().to_string(),
                    "output": output.display().to_string(),
                    "output_format": "mov",
                    "frames": frames,
                    "timestamp_ms": timestamp_ms,
                    "cue_count": track.cues.len(),
                    "bytes": written,
                    "sha256": sha256_file(&output)?,
                    "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
                }));
            }
            Err(error) => {
                drop(staged_file);
                let _ = std::fs::remove_file(&staged);
                return Err(error);
            }
        }
    }
    if !movie && extension != "ppm" {
        return Err(format!(
            "The burn action writes a .ppm picture or a .mov, .mp4 or .qt movie, got {extension:?}"
        ));
    }
    let rendered = build_canvas(input, &style, &track, timestamp_ms)?;
    let _lease = reserve_budget(rendered.canvas.rgb.len() as u64 * 4, "caption picture", yolo)?;
    let bytes = rendered.canvas.to_ppm();
    let written = staged_write(&output, &bytes, "caption picture", overwrite)?;
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "burn",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "video": video.map(|path| path.display().to_string()),
        "output": output.display().to_string(),
        "output_format": "ppm",
        "picture_source": if rendered.from_video { "video" } else { "canvas" },
        "width": rendered.canvas.width,
        "height": rendered.canvas.height,
        "frame": rendered.video_frame,
        "timestamp_ms": timestamp_ms,
        "video_timestamp_ms": rendered.video_timestamp_ms,
        "cue_count": track.cues.len(),
        "visible": rendered.visible.iter().map(|cue| cue_json(cue)).collect::<Vec<_>>(),
        "lines": rendered.report.lines,
        "glyphs": rendered.report.glyphs,
        "blocks": rendered.report.blocks.len(),
        "bytes": written,
        "sha256": sha256_file(&output)?,
        "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
    }))
}

/// Mux the caption track into a sidecar or an MP4.
fn inject_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let output = required_path(input, "output", "caption burn-in")?;
    let format = choice_field(input, "format", FORMATS)?
        .ok_or("The inject action names the output format with format")?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let strip_metadata = bool_field(input, "strip_metadata")?.unwrap_or(true);
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    let video = path_field(input, "video")?;
    refuse_existing(&output, "output", overwrite)?;
    let style = resolve_style(input)?;
    let track = load_track(&source, &channel)?;
    if format == "mp4" {
        // The container writer refuses any pre-existing destination, so an
        // allowed overwrite clears the way first.
        if overwrite {
            match std::fs::symlink_metadata(&output) {
                Ok(_) => std::fs::remove_file(&output)
                    .map_err(|error| format!("Cannot replace {}: {error}", output.display()))?,
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    return Err(format!("Cannot inspect {}: {error}", output.display()))
                }
            }
        }
        let report = inject_mp4(&track, video.as_deref(), &output, &style, yolo)?;
        let written = std::fs::metadata(&output)
            .map_err(|error| format!("Cannot verify {}: {error}", output.display()))?
            .len();
        return Ok(json!({
            "operation": "caption_burn_in",
            "action": "inject",
            "source": source.display().to_string(),
            "source_kind": track.kind.word(),
            "video": video.map(|path| path.display().to_string()),
            "output": output.display().to_string(),
            "output_format": "mp4",
            "cue_count": track.cues.len(),
            "video_samples": report.video_samples,
            "audio_tracks": report.audio_tracks,
            "audio_samples": report.audio_samples,
            "audio_skipped": report.audio_skipped,
            "subtitle_samples": report.subtitle_samples,
            "picture_rate": report.picture_rate.map(|(numerator, denominator)| {
                json!({ "numerator": numerator, "denominator": denominator })
            }),
            "strip_metadata": strip_metadata,
            "bytes": written,
            "sha256": sha256_file(&output)?,
            "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
        }));
    }
    write_sidecar(&track, &source, &output, &format, strip_metadata, overwrite)?;
    let written = std::fs::metadata(&output)
        .map_err(|error| format!("Cannot verify {}: {error}", output.display()))?
        .len();
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "inject",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "video": video.map(|path| path.display().to_string()),
        "output": output.display().to_string(),
        "output_format": format,
        "cue_count": track.cues.len(),
        "subtitle_samples": track.cues.len(),
        "strip_metadata": strip_metadata,
        "bytes": written,
        "sha256": sha256_file(&output)?,
        "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
    }))
}

/// Decode a CEA capture into a caption sidecar.
fn decode_cea_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let output = required_path(input, "output", "caption burn-in")?;
    let format = choice_field(input, "format", FORMATS)?
        .ok_or("The decode_cea action names the output format with format")?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let strip_metadata = bool_field(input, "strip_metadata")?.unwrap_or(true);
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    refuse_existing(&output, "output", overwrite)?;
    let track = load_track(&source, &channel)?;
    let packet_count = match track.kind {
        TrackKind::Sidecar => 0,
        TrackKind::Cea608 | TrackKind::Cea708 => {
            std::fs::read_to_string(&source)
                .map(|text| {
                    parse_cea_capture(&text, track.kind == TrackKind::Cea708)
                        .map(|packets| packets.len())
                        .unwrap_or(0)
                })
                .unwrap_or(0)
        }
    };
    write_sidecar(&track, &source, &output, &format, strip_metadata, overwrite)?;
    let written = std::fs::metadata(&output)
        .map_err(|error| format!("Cannot verify {}: {error}", output.display()))?
        .len();
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "decode_cea",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "cea_channel": channel,
        "output": output.display().to_string(),
        "output_format": format,
        "packet_count": packet_count,
        "cue_count": track.cues.len(),
        "bytes": written,
        "sha256": sha256_file(&output)?,
        "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
    }))
}

/// Run one caption burn-in request.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    match action.as_str() {
        "report" => report_action(input),
        "preview" => preview_action(input),
        "burn" => burn_action(input),
        "inject" => inject_action(input),
        "decode_cea" => decode_cea_action(input),
        other => Err(format!("Unknown caption burn-in action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_parsing_accepts_both_forms() {
        let input = json!({ "fill_color": "#1AB2CE" });
        assert_eq!(color_field(&input, "fill_color").unwrap(), Some([0x1A, 0xB2, 0xCE]));
        let input = json!({ "fill_color": "1AB2CE" });
        assert_eq!(color_field(&input, "fill_color").unwrap(), Some([0x1A, 0xB2, 0xCE]));
        let input = json!({ "fill_color": "#12345" });
        assert!(color_field(&input, "fill_color").is_err());
        let input = json!({ "fill_color": "#GGHHII" });
        assert!(color_field(&input, "fill_color").is_err());
    }

    #[test]
    fn opacity_and_choice_validation() {
        let input = json!({ "fill_opacity": 1.5 });
        assert!(opacity_field(&input, "fill_opacity").is_err());
        let input = json!({ "position": "centre" });
        assert!(choice_field(&input, "position", &["top", "middle", "bottom"]).is_err());
        let input = json!({ "position": "middle" });
        assert_eq!(
            choice_field(&input, "position", &["top", "middle", "bottom"]).unwrap(),
            Some("middle".to_string())
        );
    }

    #[test]
    fn cea_capture_parsing_carries_timestamps_and_bytes() {
        let text = "# a capture\n1000 14 20 91 48\n\n2000 14 2C\n";
        let packets = parse_cea_capture(text, false).unwrap();
        assert_eq!(packets.len(), 2);
        assert_eq!(packets[0].timestamp_ms, 1000);
        assert_eq!(packets[0].payload, vec![0x14, 0x20, 0x91, 0x48]);
        assert_eq!(packets[1].service, 1);
        let text = "500 3 14 20\n";
        let packets = parse_cea_capture(text, true).unwrap();
        assert_eq!(packets[0].service, 3);
        let text = "1000 14 2\n";
        assert!(parse_cea_capture(text, false).is_err());
        let text = "# only comments\n";
        assert!(parse_cea_capture(text, false).is_err());
    }

    #[test]
    fn wrapping_breaks_at_words_and_characters() {
        let font = font();
        let scale = 1;
        let usable = measure_line("MMMMM", scale);
        let lines = wrap_text("AAAA BBBB CCCC", usable, 0, scale);
        assert!(lines.len() >= 2);
        assert!(lines.iter().all(|line| measure_line(line, scale) <= usable));
        let lines = wrap_text("ABCDEFGHIJ", 0, 4, scale);
        assert_eq!(lines, vec!["ABCD", "EFGH", "IJ"]);
        let lines = wrap_text("first\nsecond", 10_000, 0, scale);
        assert_eq!(lines, vec!["first", "second"]);
        let _ = font;
    }

    #[test]
    fn style_defaults_are_all_overridable() {
        let style = resolve_style(&json!({})).unwrap();
        assert_eq!(style, Style::default());
        let input = json!({
            "width": 640, "height": 480, "font_size": 14, "line_spacing": 3,
            "position": "top", "anchor": "right", "margin_x": 5, "margin_y": 6,
            "offset_x": -2, "offset_y": 4, "wrap_chars": 12,
            "fill_color": "#FF0000", "fill_opacity": 0.5,
            "edge_color": "#00FF00", "edge_width": 2, "edge_opacity": 0.25,
            "background_box": true, "background_color": "#0000FF",
            "background_opacity": 0.75, "box_padding_x": 3, "box_padding_y": 4,
            "canvas_color": "#101010",
        });
        let style = resolve_style(&input).unwrap();
        assert_eq!(style.width, 640);
        assert_eq!(style.height, 480);
        assert_eq!(style.font_size, 14);
        assert_eq!(style.glyph_scale(), 2);
        assert_eq!(style.position, Position::Top);
        assert_eq!(style.anchor, Anchor::Right);
        assert_eq!(style.fill_color, [255, 0, 0]);
        assert_eq!(style.fill_opacity, 0.5);
        assert!(style.background_box);
        assert_eq!(style.canvas_color, [0x10, 0x10, 0x10]);
    }

    #[test]
    fn glyph_scale_reaches_the_requested_height() {
        let mut style = Style::default();
        style.font_size = 7;
        assert_eq!(style.glyph_scale(), 1);
        style.font_size = 8;
        assert_eq!(style.glyph_scale(), 2);
        style.font_size = 0;
        assert_eq!(style.glyph_scale(), 1);
    }

    #[test]
    fn placement_stays_on_the_picture_when_it_fits() {
        assert_eq!(clamp_placement(10, 20, 100), 10);
        assert_eq!(clamp_placement(95, 20, 100), 80);
        assert_eq!(clamp_placement(-5, 20, 100), 0);
        // An oversized block keeps one of its edges reachable: the anchored
        // origin clamps into the band that leaves part of the block on the
        // picture.
        assert_eq!(clamp_placement(200, 500, 100), 0);
        assert_eq!(clamp_placement(-600, 500, 100), -400);
    }

    #[test]
    fn action_allow_lists_cover_the_shared_style() {
        for action in ACTIONS {
            let allowed = allowed_fields_for_action(action).unwrap();
            for field in COMMON_FIELDS {
                assert!(
                    allowed.contains(field),
                    "{action} is missing the shared field {field}"
                );
            }
        }
        assert!(allowed_fields_for_action("nope").is_err());
    }
}