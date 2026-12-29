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

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use crate::captions_engine;
use crate::color_scopes::{self, VideoSelection};
use crate::memory_budget;
use crate::motion_graphics::{self as lettering, Font, Glyph, GlyphCoverage};
use crate::screen_capture::frame::Frame as CaptureFrame;
use crate::screen_capture::studio::encoder::{
    Packet as CapturePacket, PacketKind as CapturePacketKind, PacketSink,
};

/// The operation error channel: one human sentence per failure.
pub type R<T> = Result<T, String>;

/// One RGB colour held as 8-bit samples.
pub type Rgb = [u8; 3];

/// The actions the operation answers.
pub const ACTIONS: &[&str] = &[
    "report",
    "preview",
    "burn",
    "inject",
    "decode_cea",
    "live_start",
    "live_ingest",
    "live_status",
    "live_stop",
];

/// The output formats the muxing actions write.
pub const FORMATS: &[&str] = &["srt", "vtt", "ass", "ttml", "mp4"];

/// The video output codecs accepted for caption burn-in.
pub const VIDEO_CODECS: &[&str] = &[
    "auto",
    "h264",
    "hevc",
    "prores",
    "prores_4444",
    "prores_4444_xq",
    "png",
];

/// The output bit depths accepted for caption burn-in (`"source"` preserves the
/// input bit depth end to end without narrowing).
pub const OUTPUT_DEPTHS: &[&str] = &["source", "8", "10", "12", "16"];

/// The encoder rate-control modes accepted for caption burn-in.
pub const RATE_CONTROLS: &[&str] = &["auto", "crf", "cqp", "vbr", "cbr", "lossless"];

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BurnVideoCodec {
    #[default]
    Auto,
    H264,
    Hevc,
    ProRes,
    ProRes4444,
    ProRes4444Xq,
    Png,
}

impl BurnVideoCodec {
    fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "h264" => Ok(Self::H264),
            "hevc" => Ok(Self::Hevc),
            "prores" => Ok(Self::ProRes),
            "prores_4444" => Ok(Self::ProRes4444),
            "prores_4444_xq" => Ok(Self::ProRes4444Xq),
            "png" => Ok(Self::Png),
            other => Err(format!(
                "Unknown codec {other:?}; the choices are {}",
                VIDEO_CODECS.join(", ")
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum BurnRateControl {
    #[default]
    Auto,
    Crf,
    Cqp,
    Vbr,
    Cbr,
    Lossless,
}

impl BurnRateControl {
    fn parse(text: &str) -> R<Self> {
        match text.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "crf" => Ok(Self::Crf),
            "cqp" => Ok(Self::Cqp),
            "vbr" => Ok(Self::Vbr),
            "cbr" => Ok(Self::Cbr),
            "lossless" => Ok(Self::Lossless),
            other => Err(format!(
                "Unknown rate_control {other:?}; the choices are {}",
                RATE_CONTROLS.join(", ")
            )),
        }
    }
}

/// Runtime-configurable video encoding parameters for caption burn-in.
#[derive(Clone, Debug, Default)]
struct BurnVideoOptions {
    codec: BurnVideoCodec,
    output_depth: Option<u8>,
    rate_control: BurnRateControl,
    quality: Option<u8>,
    bitrate_kbps: Option<u32>,
    gop: Option<u32>,
    workers: usize,
}

/// The sidecar formats that can be requested as simultaneous companion outputs.
pub const SIDECAR_FORMATS: &[&str] = &["srt", "vtt", "ass", "ttml"];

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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Position {
    Top,
    Middle,
    Bottom,
}

/// The horizontal alignment of a caption block against the picture edge.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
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

const REPORT_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "fill_color",
    "fill_opacity",
    "font_size",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "position",
    "source",
    "timestamp_ms",
    "width",
    "wrap_chars",
    "yolo",
];

const PREVIEW_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "fill_color",
    "fill_opacity",
    "font_size",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "output",
    "overwrite",
    "position",
    "source",
    "timestamp_ms",
    "video",
    "width",
    "wrap_chars",
    "yolo",
];

const BURN_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "bitrate_kbps",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "codec",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "embed_subtitle",
    "embedded_output",
    "fill_color",
    "fill_opacity",
    "font_size",
    "frame",
    "gop",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "output",
    "output_depth",
    "overwrite",
    "position",
    "quality",
    "rate_control",
    "sidecar_dir",
    "sidecars",
    "source",
    "strip_metadata",
    "timestamp_ms",
    "video",
    "width",
    "workers",
    "wrap_chars",
    "yolo",
];

const INJECT_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "bitrate_kbps",
    "box_padding_x",
    "box_padding_y",
    "burn_in",
    "burned_output",
    "canvas_color",
    "cea_channel",
    "codec",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "fill_color",
    "fill_opacity",
    "font_size",
    "format",
    "gop",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "output",
    "output_depth",
    "overwrite",
    "position",
    "quality",
    "rate_control",
    "sidecar_dir",
    "sidecars",
    "source",
    "strip_metadata",
    "video",
    "width",
    "workers",
    "wrap_chars",
    "yolo",
];

const DECODE_CEA_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "fill_color",
    "fill_opacity",
    "font_size",
    "format",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "output",
    "overwrite",
    "position",
    "sidecar_dir",
    "sidecars",
    "source",
    "strip_metadata",
    "width",
    "wrap_chars",
    "yolo",
];

const LIVE_START_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "bitrate_kbps",
    "box_padding_x",
    "box_padding_y",
    "burn_in",
    "canvas_color",
    "cea_channel",
    "codec",
    "connection",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "embed_subtitle",
    "embedded_output",
    "fill_color",
    "fill_opacity",
    "font_size",
    "gop",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "output",
    "output_depth",
    "overwrite",
    "position",
    "quality",
    "rate_control",
    "sidecar_dir",
    "sidecars",
    "source",
    "strip_metadata",
    "video",
    "width",
    "workers",
    "wrap_chars",
    "yolo",
];

const LIVE_INGEST_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "connection",
    "duration_ms",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "fill_color",
    "fill_opacity",
    "font_size",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "packet_hex",
    "packets",
    "position",
    "sei_hex",
    "service",
    "source",
    "text",
    "timestamp_ms",
    "width",
    "wrap_chars",
    "yolo",
];

const LIVE_STATUS_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "connection",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "fill_color",
    "fill_opacity",
    "font_size",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "position",
    "source",
    "timestamp_ms",
    "width",
    "wrap_chars",
    "yolo",
];

const LIVE_STOP_FIELDS: &[&str] = &[
    "action",
    "anchor",
    "background_box",
    "background_color",
    "background_opacity",
    "box_padding_x",
    "box_padding_y",
    "canvas_color",
    "cea_channel",
    "connection",
    "edge_color",
    "edge_opacity",
    "edge_width",
    "embed_subtitle",
    "embedded_output",
    "fill_color",
    "fill_opacity",
    "font_size",
    "height",
    "line_spacing",
    "margin_x",
    "margin_y",
    "offset_x",
    "offset_y",
    "output",
    "overwrite",
    "position",
    "sidecar_dir",
    "sidecars",
    "source",
    "strip_metadata",
    "timestamp_ms",
    "video",
    "width",
    "wrap_chars",
    "yolo",
];

/// The fields one action reads, in static sorted allow-list order.
///
/// The style fields ride along with every action so a persisted caption
/// style survives a settings merge into any action; the actions that do not
/// render simply do not read them. Returning a static slice guarantees zero
/// heap allocations on UI redraws and repeated request validation.
pub fn allowed_fields_for_action(action: &str) -> R<&'static [&'static str]> {
    match action {
        "report" => Ok(REPORT_FIELDS),
        "preview" => Ok(PREVIEW_FIELDS),
        "burn" => Ok(BURN_FIELDS),
        "inject" => Ok(INJECT_FIELDS),
        "decode_cea" => Ok(DECODE_CEA_FIELDS),
        "live_start" => Ok(LIVE_START_FIELDS),
        "live_ingest" => Ok(LIVE_INGEST_FIELDS),
        "live_status" => Ok(LIVE_STATUS_FIELDS),
        "live_stop" => Ok(LIVE_STOP_FIELDS),
        other => Err(format!("Unknown caption burn-in action {other}")),
    }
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
    path_field(input, key)?.ok_or_else(|| format!("The {what} names a file with {key}"))
}

fn uint_field(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) if number.is_u64() => Ok(Some(number.as_u64().unwrap())),
        Some(Value::Number(number))
            if number.is_f64() && number.as_f64().unwrap().fract() == 0.0 =>
        {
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
        Some(Value::Number(number))
            if number.is_f64() && number.as_f64().unwrap().fract() == 0.0 =>
        {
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
    Ok(Some([(value >> 16) as u8, (value >> 8) as u8, value as u8]))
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

/// Read the requested companion sidecar format list (`srt`, `vtt`, `ass`, `ttml`).
/// Accepts either a JSON array of format names or a comma-separated string.
fn sidecar_formats_field(input: &Value, key: &str) -> R<Vec<String>> {
    let raw: Vec<String> = match input.get(key) {
        None | Some(Value::Null) => return Ok(Vec::new()),
        Some(Value::String(text)) => text
            .split(',')
            .map(str::trim)
            .filter(|part| !part.is_empty())
            .map(|part| part.to_ascii_lowercase())
            .collect(),
        Some(Value::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let text = item
                    .as_str()
                    .ok_or_else(|| format!("Every entry in {key} must be a sidecar format name"))?;
                let trimmed = text.trim().to_ascii_lowercase();
                if trimmed.is_empty() {
                    return Err(format!("Every entry in {key} must be non-empty"));
                }
                out.push(trimmed);
            }
            out
        }
        Some(_) => {
            return Err(format!(
                "The {key} field must be a list of sidecar formats or a comma-separated string"
            ));
        }
    };
    let mut unique = Vec::with_capacity(raw.len());
    for fmt in raw {
        if !SIDECAR_FORMATS.contains(&fmt.as_str()) {
            return Err(format!(
                "Unknown sidecar format {fmt:?}; the choices are {}",
                SIDECAR_FORMATS.join(", ")
            ));
        }
        if !unique.contains(&fmt) {
            unique.push(fmt);
        }
    }
    Ok(unique)
}

fn parse_hex_bytes(text: &str, key: &str) -> R<Vec<u8>> {
    let hex: String = text.split_whitespace().collect();
    if hex.is_empty() || hex.len() % 2 != 0 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
        return Err(format!("The {key} field must carry hex byte pairs"));
    }
    Ok((0..hex.len() / 2)
        .map(|offset| u8::from_str_radix(&hex[offset * 2..offset * 2 + 2], 16).unwrap_or(0))
        .collect())
}

/// Resolve companion sidecar paths alongside `primary` (or inside `sidecar_dir`).
fn resolve_sidecar_paths(
    primary: &Path,
    sidecar_dir: Option<&Path>,
    formats: &[String],
) -> R<Vec<(String, PathBuf)>> {
    if formats.is_empty() {
        return Ok(Vec::new());
    }
    let stem = primary
        .file_stem()
        .and_then(|value| value.to_str())
        .filter(|value| !value.is_empty())
        .unwrap_or("captions");
    let base_dir: PathBuf = match sidecar_dir {
        Some(dir) => dir.to_path_buf(),
        None => primary
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .map(Path::to_path_buf)
            .unwrap_or_else(|| PathBuf::from(".")),
    };
    Ok(formats
        .iter()
        .map(|format| (format.clone(), base_dir.join(format!("{stem}.{format}"))))
        .collect())
}

/// Default sibling `.mp4` path when `embed_subtitle` is requested on a `.mov`/`.qt` burn
/// without an explicit `embedded_output`.
fn default_embedded_mp4_path(output: &Path) -> PathBuf {
    output.with_extension("mp4")
}

fn parse_output_depth(input: &Value) -> R<Option<u8>> {
    match input.get("output_depth") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => match text.trim().to_ascii_lowercase().as_str() {
            "" | "source" => Ok(None),
            "8" => Ok(Some(8)),
            "10" => Ok(Some(10)),
            "12" => Ok(Some(12)),
            "16" => Ok(Some(16)),
            other => Err(format!(
                "Unknown output_depth {other:?}; the choices are {}",
                OUTPUT_DEPTHS.join(", ")
            )),
        },
        Some(Value::Number(num)) => match num.as_u64() {
            Some(8) => Ok(Some(8)),
            Some(10) => Ok(Some(10)),
            Some(12) => Ok(Some(12)),
            Some(16) => Ok(Some(16)),
            _ => Err(format!(
                "Unknown output_depth {num}; the choices are {}",
                OUTPUT_DEPTHS.join(", ")
            )),
        },
        Some(_) => Err(format!(
            "The output_depth field must be one of {}",
            OUTPUT_DEPTHS.join(", ")
        )),
    }
}

fn resolve_burn_video_options(input: &Value) -> R<BurnVideoOptions> {
    let codec = match choice_field(input, "codec", VIDEO_CODECS)? {
        Some(text) => BurnVideoCodec::parse(&text)?,
        None => BurnVideoCodec::Auto,
    };
    let output_depth = parse_output_depth(input)?;
    let rate_control = match choice_field(input, "rate_control", RATE_CONTROLS)? {
        Some(text) => BurnRateControl::parse(&text)?,
        None => BurnRateControl::Auto,
    };
    let quality = match uint_field(input, "quality")? {
        Some(value) if value <= 51 => Some(value as u8),
        Some(value) => {
            return Err(format!(
                "The quality field ({value}) must be between 0 and 51"
            ));
        }
        None => None,
    };
    let bitrate_kbps = uint_field(input, "bitrate_kbps")?
        .map(|value| clamp_u64_to_u32(value, "bitrate_kbps"))
        .transpose()?
        .filter(|&v| v > 0);
    let gop = uint_field(input, "gop")?
        .map(|value| clamp_u64_to_u32(value, "gop"))
        .transpose()?
        .filter(|&v| v > 0);
    let workers = uint_field(input, "workers")?
        .map(|value| clamp_u64_to_usize(value, "workers"))
        .transpose()?
        .unwrap_or(0);
    Ok(BurnVideoOptions {
        codec,
        output_depth,
        rate_control,
        quality,
        bitrate_kbps,
        gop,
        workers,
    })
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
    // The caption source is required by offline actions and optional for live actions.
    let source = if matches!(
        action.as_str(),
        "report" | "preview" | "burn" | "inject" | "decode_cea"
    ) {
        let path = required_path(input, "source", "caption burn-in")?;
        reject_traversal(&path, "source")?;
        Some(path)
    } else {
        let path = path_field(input, "source")?;
        if let Some(ref p) = path {
            reject_traversal(p, "source")?;
        }
        path
    };
    let _ = choice_field(input, "cea_channel", CEA_CHANNELS)?;
    if let Some(ref conn_path) = path_field(input, "connection")? {
        reject_traversal(conn_path, "connection")?;
    }
    let video = path_field(input, "video")?;
    if let Some(ref video_path) = video {
        reject_traversal(video_path, "video")?;
    }
    let output = if matches!(
        action.as_str(),
        "preview" | "burn" | "inject" | "decode_cea"
    ) {
        let path = required_path(input, "output", "caption burn-in")?;
        reject_traversal(&path, "output")?;
        Some(path)
    } else {
        let path = path_field(input, "output")?;
        if let Some(ref p) = path {
            reject_traversal(p, "output")?;
        }
        path
    };
    let embedded_output = path_field(input, "embedded_output")?;
    if let Some(ref p) = embedded_output {
        reject_traversal(p, "embedded_output")?;
    }
    let burned_output = path_field(input, "burned_output")?;
    if let Some(ref p) = burned_output {
        reject_traversal(p, "burned_output")?;
    }
    let sidecar_dir = path_field(input, "sidecar_dir")?;
    if let Some(ref p) = sidecar_dir {
        reject_traversal(p, "sidecar_dir")?;
    }
    let sidecars = sidecar_formats_field(input, "sidecars")?;

    let embed_subtitle = bool_field(input, "embed_subtitle")?.unwrap_or(false);
    let _ = bool_field(input, "burn_in")?;

    // Check every input/output and output/output path collision upfront before
    // any file is created, overwritten or deleted.
    let mut inputs: Vec<(&str, PathBuf)> = Vec::new();
    if let Some(ref p) = source {
        inputs.push(("source", p.clone()));
    }
    if let Some(ref p) = video {
        inputs.push(("video", p.clone()));
    }
    if let (Some(ref s), Some(ref v)) = (&source, &video) {
        if same_path(s, v) {
            return Err("The source and the video are the same file".into());
        }
    }
    let mut outputs: Vec<(String, PathBuf)> = Vec::new();
    if let Some(ref p) = output {
        outputs.push(("output".to_string(), p.clone()));
    }
    if let Some(ref p) = embedded_output {
        outputs.push(("embedded_output".to_string(), p.clone()));
    } else if action == "burn" && embed_subtitle {
        if let Some(ref out_path) = output {
            let ext = out_path
                .extension()
                .and_then(|value| value.to_str())
                .map(|value| value.to_ascii_lowercase())
                .unwrap_or_default();
            if matches!(ext.as_str(), "mov" | "qt") {
                outputs.push((
                    "embedded_output".to_string(),
                    default_embedded_mp4_path(out_path),
                ));
            }
        }
    }
    if let Some(ref p) = burned_output {
        outputs.push(("burned_output".to_string(), p.clone()));
    }
    if !sidecars.is_empty() {
        let anchor_path = output
            .as_deref()
            .or(embedded_output.as_deref())
            .or(burned_output.as_deref());
        if let Some(anchor) = anchor_path {
            for (fmt, path) in resolve_sidecar_paths(anchor, sidecar_dir.as_deref(), &sidecars)? {
                reject_traversal(&path, &format!("sidecar ({fmt})"))?;
                outputs.push((format!("sidecar ({fmt})"), path));
            }
        }
    }
    check_path_collisions(&inputs, &outputs)?;

    if matches!(action.as_str(), "inject" | "decode_cea") {
        let format = choice_field(input, "format", FORMATS)?
            .ok_or_else(|| format!("The {action} action names the output format with format"))?;
        if action == "decode_cea" && format == "mp4" {
            return Err(
                "The decode_cea action writes a caption sidecar; mp4 muxing is the inject action"
                    .into(),
            );
        }
    }
    if action == "decode_cea" {
        if let Some(ref source_path) = source {
            // SCC and MCC are CEA captures in container clothing; a plain SRT,
            // WebVTT, ASS or TTML sidecar is not one.
            let extension = source_path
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
    }
    if action == "live_ingest" {
        if let Some(hex) = text_field(input, "packet_hex")? {
            let _ = parse_hex_bytes(&hex, "packet_hex")?;
        }
        if let Some(hex) = text_field(input, "sei_hex")? {
            let _ = parse_hex_bytes(&hex, "sei_hex")?;
        }
        if let Some(packets) = input.get("packets") {
            if !packets.is_null() {
                let list = packets
                    .as_array()
                    .ok_or("The packets field must be an array of caption packet objects")?;
                for item in list {
                    if !item.is_object() {
                        return Err("Every entry in packets must be a JSON object".into());
                    }
                    let _ = uint_field(item, "timestamp_ms")?;
                    let _ = uint_field(item, "service")?;
                    if let Some(hex) = text_field(item, "packet_hex")? {
                        let _ = parse_hex_bytes(&hex, "packet_hex")?;
                    }
                    if let Some(hex) = text_field(item, "sei_hex")? {
                        let _ = parse_hex_bytes(&hex, "sei_hex")?;
                    }
                    let _ = text_field(item, "text")?;
                    let _ = uint_field(item, "duration_ms")?;
                }
            }
        }
        let _ = text_field(input, "text")?;
    }
    // Every field the request carries is type-checked even when the action
    // will not read it, so a malformed persisted value fails here instead of
    // somewhere deeper.
    let _ = resolve_style(input)?;
    let _ = resolve_burn_video_options(input)?;
    for key in [
        "timestamp_ms",
        "frame",
        "bitrate_kbps",
        "gop",
        "workers",
        "duration_ms",
        "service",
    ] {
        let _ = uint_field(input, key)?;
    }
    for key in [
        "strip_metadata",
        "yolo",
        "overwrite",
        "background_box",
        "embed_subtitle",
        "burn_in",
    ] {
        let _ = bool_field(input, key)?;
    }
    Ok(action)
}

/// Validate one persisted caption burn-in default document.
pub fn validate_saved_defaults(values: &Map<String, Value>) -> R<()> {
    let synthetic = Value::Object(values.clone());
    let _ = resolve_style(&synthetic)?;
    let _ = resolve_burn_video_options(&synthetic)?;
    for key in [
        "timestamp_ms",
        "frame",
        "bitrate_kbps",
        "gop",
        "workers",
        "duration_ms",
        "service",
    ] {
        let _ = uint_field(&synthetic, key)?;
    }
    for key in [
        "strip_metadata",
        "yolo",
        "overwrite",
        "background_box",
        "embed_subtitle",
        "burn_in",
    ] {
        let _ = bool_field(&synthetic, key)?;
    }
    let _ = sidecar_formats_field(&synthetic, "sidecars")?;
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
        "timestamp_ms" | "frame" | "bitrate_kbps" | "gop" | "workers" | "duration_ms"
        | "service" => {
            let _ = uint_field(&synthetic, field)?;
        }
        "quality" | "codec" | "output_depth" | "rate_control" => {
            let _ = resolve_burn_video_options(&synthetic)?;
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
        "sidecars" => {
            let _ = sidecar_formats_field(&synthetic, field)?;
        }
        "source" | "output" | "video" | "embedded_output" | "burned_output" | "sidecar_dir"
        | "connection" | "packet_hex" | "sei_hex" | "text" => {
            let _ = text_field(&synthetic, field)?;
        }
        "background_box" | "strip_metadata" | "yolo" | "overwrite" | "embed_subtitle"
        | "burn_in" => {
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
                format!(
                    "The capture line {} does not start with a timestamp",
                    index + 1
                )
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
        if hex.is_empty() || hex.len() % 2 != 0 || !hex.chars().all(|c| c.is_ascii_hexdigit()) {
            return Err(format!(
                "The capture line {} does not carry hex byte pairs",
                index + 1
            ));
        }
        let payload = (0..hex.len() / 2)
            .map(|offset| u8::from_str_radix(&hex[offset * 2..offset * 2 + 2], 16).unwrap_or(0))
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
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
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
        format!(
            "Cannot read the caption source {}: {error}",
            source.display()
        )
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
                .map(|packet| (packet.payload.clone(), packet.timestamp_ms, packet.service))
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
            .checked_mul(
                usize::try_from(height).map_err(|_| "Picture height overflow".to_string())?,
            )
            .ok_or_else(|| "Picture byte count overflows memory accounting".to_string())?
            * 3;
        let mut rgb = vec![0u8; count];
        for pixel in rgb.chunks_exact_mut(3) {
            pixel.copy_from_slice(&color);
        }
        Ok(Canvas { width, height, rgb })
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
        Ok(Canvas { width, height, rgb })
    }

    /// A picture from a live BGRA capture buffer (`[B, G, R, A]` per pixel).
    pub fn from_bgra(width: u32, height: u32, bgra: &[u8]) -> R<Canvas> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "Live capture picture geometry overflows".to_string())?;
        if bgra.len() != expected {
            return Err(format!(
                "Live capture picture holds {} bytes, expected {expected} for {width}x{height}",
                bgra.len()
            ));
        }
        let mut rgb = Vec::with_capacity((width as usize) * (height as usize) * 3);
        for pixel in bgra.chunks_exact(4) {
            rgb.push(pixel[2]);
            rgb.push(pixel[1]);
            rgb.push(pixel[0]);
        }
        Ok(Canvas { width, height, rgb })
    }

    /// Write this RGB picture back into a live BGRA capture buffer, preserving alpha.
    pub fn write_bgra(&self, bgra: &mut [u8]) -> R<()> {
        let expected = (self.width as usize)
            .checked_mul(self.height as usize)
            .and_then(|n| n.checked_mul(4))
            .ok_or_else(|| "Live capture picture geometry overflows".to_string())?;
        if bgra.len() != expected {
            return Err(format!(
                "Live capture destination holds {} bytes, expected {expected} for {}x{}",
                bgra.len(),
                self.width,
                self.height
            ));
        }
        for (rgb, dst) in self.rgb.chunks_exact(3).zip(bgra.chunks_exact_mut(4)) {
            dst[0] = rgb[2];
            dst[1] = rgb[1];
            dst[2] = rgb[0];
        }
        Ok(())
    }

    fn blend(&mut self, x: usize, y: usize, color: Rgb, opacity: f32) {
        let index = (y * self.width as usize + x) * 3;
        for channel in 0..3 {
            let source = color[channel] as f32;
            let destination = self.rgb[index + channel] as f32;
            self.rgb[index + channel] = (source * opacity + destination * (1.0 - opacity))
                .round()
                .min(255.0) as u8;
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
        let mut out = format!("P6\n{} {}\n255\n", self.width, self.height).into_bytes();
        out.extend_from_slice(&self.rgb);
        out
    }
}

/// A full-precision 16-bit RGB picture the caption is composited onto without
/// narrowing 10-, 12-, or 16-bit video sources to 8-bit.
pub struct Canvas16 {
    /// The picture width in pixels.
    pub width: u32,
    /// The picture height in pixels.
    pub height: u32,
    /// Active sample bit depth (`8`, `10`, `12`, or `16`).
    pub depth: u8,
    /// Interleaved 16-bit RGB samples (`0..=65535`), three per pixel.
    pub rgb: Vec<u16>,
    /// Per-pixel mask tracking which pixels were modified by caption rendering
    /// so untouched pixels in native high-bit-depth YUV paths remain bit-exact.
    touched: Vec<bool>,
}

impl Canvas16 {
    /// Build a 16-bit canvas from planar 16-bit RGB buffers.
    pub fn from_planar_rgb16(
        width: u32,
        height: u32,
        depth: u8,
        red: &[u16],
        green: &[u16],
        blue: &[u16],
    ) -> R<Canvas16> {
        let pixels = usize::try_from(width)
            .map_err(|_| "Picture width overflow".to_string())?
            .checked_mul(
                usize::try_from(height).map_err(|_| "Picture height overflow".to_string())?,
            )
            .ok_or_else(|| "Picture dimensions overflow".to_string())?;
        if red.len() < pixels || green.len() < pixels || blue.len() < pixels {
            return Err("Decoded 16-bit RGB planes are shorter than picture dimensions".into());
        }
        let mut rgb = Vec::with_capacity(pixels.saturating_mul(3));
        for i in 0..pixels {
            rgb.push(red[i]);
            rgb.push(green[i]);
            rgb.push(blue[i]);
        }
        Ok(Canvas16 {
            width,
            height,
            depth: depth.clamp(8, 16),
            rgb,
            touched: vec![false; pixels],
        })
    }

    /// Build a 16-bit canvas directly from a `color_scopes::Frame` without
    /// narrowing its bit depth.
    pub fn from_video_frame(frame: &color_scopes::Frame) -> R<Canvas16> {
        let width = u32::try_from(frame.width).map_err(|_| "Picture width overflow".to_string())?;
        let height =
            u32::try_from(frame.height).map_err(|_| "Picture height overflow".to_string())?;
        Self::from_planar_rgb16(
            width,
            height,
            frame.depth,
            &frame.red,
            &frame.green,
            &frame.blue,
        )
    }

    fn blend(&mut self, x: usize, y: usize, color: Rgb, opacity: f32) {
        let pixel_index = y * self.width as usize + x;
        let index = pixel_index * 3;
        let alpha = f64::from(opacity).clamp(0.0, 1.0);
        for channel in 0..3 {
            let source = f64::from(color[channel]) * 257.0;
            let destination = f64::from(self.rgb[index + channel]);
            self.rgb[index + channel] = (source * alpha + destination * (1.0 - alpha))
                .round()
                .clamp(0.0, 65535.0) as u16;
        }
        self.touched[pixel_index] = true;
    }

    /// Fill one rectangle, clipped to the picture, blended at `opacity` in
    /// full 16-bit precision.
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

    /// Draw one glyph at one scale, blended at `opacity` in 16-bit precision.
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

    /// Convert back into a `color_scopes::Frame` preserving `depth` and colour tags.
    fn to_video_frame(
        &self,
        alpha: Option<Vec<u16>>,
        primaries: Option<u16>,
        transfer: Option<u16>,
        matrix: Option<u16>,
    ) -> color_scopes::Frame {
        let pixels = (self.width as usize) * (self.height as usize);
        let mut red = Vec::with_capacity(pixels);
        let mut green = Vec::with_capacity(pixels);
        let mut blue = Vec::with_capacity(pixels);
        for px in self.rgb.chunks_exact(3) {
            red.push(px[0]);
            green.push(px[1]);
            blue.push(px[2]);
        }
        color_scopes::Frame {
            width: self.width as usize,
            height: self.height as usize,
            red,
            green,
            blue,
            depth: self.depth,
            alpha,
            primaries,
            transfer,
            matrix,
        }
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
pub fn layout_blocks(
    style: &Style,
    canvas_width: u32,
    canvas_height: u32,
    texts: &[String],
) -> Vec<BlockLayout> {
    let scale = style.glyph_scale();
    let cell = CELL_ROWS * scale;
    let usable = style.usable_width(canvas_width);
    let mut blocks: Vec<BlockLayout> = texts
        .iter()
        .map(|text| {
            let lines = wrap_text(text, usable, style.wrap_chars, scale);
            let width = lines
                .iter()
                .map(|line| measure_line(line, scale))
                .max()
                .unwrap_or(0);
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
        Anchor::Right => {
            i64::from(canvas_width.saturating_sub(style.margin_x.saturating_add(stack_width)))
        }
    } + i64::from(style.offset_x);
    let base_y = match style.position {
        Position::Top => i64::from(style.margin_y),
        Position::Middle => i64::from(canvas_height.saturating_sub(stack_height) / 2),
        Position::Bottom => {
            i64::from(canvas_height.saturating_sub(style.margin_y.saturating_add(stack_height)))
        }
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
            let width = block
                .width
                .saturating_add(style.box_padding_x.saturating_mul(2));
            let height = block
                .height
                .saturating_add(style.box_padding_y.saturating_mul(2));
            canvas.fill_rect(
                x,
                y,
                width.max(1),
                height.max(1),
                style.background_color,
                style.background_opacity,
            );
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
                                Some(glyph) => canvas.draw_glyph(
                                    glyph,
                                    pen + dx,
                                    line_y + dy,
                                    scale,
                                    style.edge_color,
                                    style.edge_opacity,
                                ),
                                None => canvas.draw_missing_glyph(
                                    pen + dx,
                                    line_y + dy,
                                    scale,
                                    style.edge_color,
                                    style.edge_opacity,
                                ),
                            }
                        }
                    }
                }
                if style.fill_opacity > 0.0 {
                    match glyph {
                        Some(glyph) => canvas.draw_glyph(
                            glyph,
                            pen,
                            line_y,
                            scale,
                            style.fill_color,
                            style.fill_opacity,
                        ),
                        None => canvas.draw_missing_glyph(
                            pen,
                            line_y,
                            scale,
                            style.fill_color,
                            style.fill_opacity,
                        ),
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

/// Composite the visible caption texts onto a full-precision 16-bit picture.
pub fn render_cues_16(
    canvas: &mut Canvas16,
    style: &Style,
    cues: &[&LoadedCue],
) -> R<RenderReport> {
    let texts: Vec<String> = cues.iter().map(|cue| cue.text.clone()).collect();
    let blocks = layout_blocks(style, canvas.width, canvas.height, &texts);
    let scale = style.glyph_scale();
    let cell = CELL_ROWS * scale;
    let mut report = RenderReport::default();
    if style.background_box && (style.background_opacity > 0.0) {
        for block in &blocks {
            let x = block.x - i64::from(style.box_padding_x);
            let y = block.y - i64::from(style.box_padding_y);
            let width = block
                .width
                .saturating_add(style.box_padding_x.saturating_mul(2));
            let height = block
                .height
                .saturating_add(style.box_padding_y.saturating_mul(2));
            canvas.fill_rect(
                x,
                y,
                width.max(1),
                height.max(1),
                style.background_color,
                style.background_opacity,
            );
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
                                Some(glyph) => canvas.draw_glyph(
                                    glyph,
                                    pen + dx,
                                    line_y + dy,
                                    scale,
                                    style.edge_color,
                                    style.edge_opacity,
                                ),
                                None => canvas.draw_missing_glyph(
                                    pen + dx,
                                    line_y + dy,
                                    scale,
                                    style.edge_color,
                                    style.edge_opacity,
                                ),
                            }
                        }
                    }
                }
                if style.fill_opacity > 0.0 {
                    match glyph {
                        Some(glyph) => canvas.draw_glyph(
                            glyph,
                            pen,
                            line_y,
                            scale,
                            style.fill_color,
                            style.fill_opacity,
                        ),
                        None => canvas.draw_missing_glyph(
                            pen,
                            line_y,
                            scale,
                            style.fill_color,
                            style.fill_opacity,
                        ),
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
    let timescale = i128::from(video.timescale.max(1));
    let mut tick: i128 = 0;
    let mut order: Vec<(i128, usize)> = video
        .sample_durations
        .iter()
        .enumerate()
        .map(|(index, &duration)| {
            let pts = tick + i128::from(video.composition_offsets.get(index).copied().unwrap_or(0));
            tick += i128::from(duration);
            (pts, index)
        })
        .collect();
    order.sort_by_key(|&(pts, _)| pts);
    Ok(order
        .iter()
        .map(|&(pts, _)| {
            if pts <= 0 {
                0u64
            } else {
                let ms = (pts * 1000 + timescale / 2) / timescale;
                u64::try_from(ms).unwrap_or(u64::MAX)
            }
        })
        .collect())
}

/// Burn the caption into every picture of a video and write a lossless MOV.
///
/// The movie writer is the product's own picture renderer, registered by the
/// command line front end; it hands over the pictures in display order, and
/// the caption of each picture is the caption that is on screen at its
/// presentation time. High-bit-depth sources (10/12/16-bit) preserve their
/// full 16-bit precision end to end.
fn burn_movie(
    source: &Path,
    output: &Path,
    out: &mut std::fs::File,
    style: &Style,
    track: &LoadedTrack,
    output_depth: Option<u8>,
    yolo: bool,
    cancelled: &dyn Fn() -> bool,
) -> R<(usize, u8, u8)> {
    let writer = *crate::color_scopes::MOVIE_WRITER
        .get()
        .ok_or("Video burn-in requires the movie runtime")?;
    let timestamps = presentation_timestamps_ms(source)?;
    let counter = std::cell::Cell::new(0usize);
    let mut written = 0usize;
    let mut observed_source_depth = 8u8;
    let mut observed_output_depth = output_depth.unwrap_or(8);
    writer(source, output, out, true, cancelled, &mut |picture| {
        let index = counter.get();
        counter.set(index + 1);
        let timestamp_ms = timestamps.get(index).copied().unwrap_or(0);
        let visible = track.visible_at(timestamp_ms);
        let src_depth = picture.depth.clamp(8, 16);
        observed_source_depth = observed_source_depth.max(src_depth);
        let target_depth = output_depth.unwrap_or(src_depth);
        observed_output_depth = target_depth;
        let mut canvas = Canvas16::from_video_frame(&picture)?;
        canvas.depth = target_depth;
        let _lease = reserve_budget(
            (canvas.rgb.len() * std::mem::size_of::<u16>()) as u64 * 4,
            "caption burn-in picture",
            yolo,
        )?;
        let _report = render_cues_16(&mut canvas, style, &visible)?;
        let out_frame = canvas.to_video_frame(
            picture.alpha.clone(),
            picture.primaries,
            picture.transfer,
            picture.matrix,
        );
        written += 1;
        crate::color_scopes::media::encode_png(&out_frame)
    })?;
    Ok((written, observed_source_depth, observed_output_depth))
}

fn resolve_burn_colour(
    width: u32,
    height: u32,
    vui: (Option<u16>, Option<u16>, Option<u16>, Option<bool>),
    container: Option<(u16, u16, u16, Option<bool>)>,
) -> (Option<u16>, Option<u16>, u16, bool) {
    let pick = |a: Option<u16>, b: Option<u16>| a.filter(|&v| v != 2).or(b.filter(|&v| v != 2));
    let c_p = container.map(|c| c.0);
    let c_t = container.map(|c| c.1);
    let c_m = container.map(|c| c.2);
    let c_f = container.and_then(|c| c.3);
    let primaries = pick(vui.0, c_p);
    let transfer = pick(vui.1, c_t);
    let matrix = pick(vui.2, c_m)
        .filter(|&m| m != 0 || matches!(vui.2, Some(0)) || matches!(c_m, Some(0)))
        .unwrap_or_else(|| {
            if primaries == Some(9) {
                9
            } else if width >= 1280 || height >= 720 {
                1
            } else {
                6
            }
        });
    let full_range = vui.3.or(c_f).unwrap_or(false);
    (primaries, transfer, matrix, full_range)
}

fn hevc_track_info(hvcc: &[u8]) -> (u8, disc_library::time_remap::ChromaSubsampling) {
    match crate::hevc_av1::parse_hvcc(hvcc) {
        Ok(cfg) => {
            let depth = cfg.bit_depth_luma.max(cfg.bit_depth_chroma).clamp(8, 16);
            let chroma = match cfg.chroma_format {
                2 => disc_library::time_remap::ChromaSubsampling::Yuv422,
                3 => disc_library::time_remap::ChromaSubsampling::Yuv444,
                _ => disc_library::time_remap::ChromaSubsampling::Yuv420,
            };
            (depth, chroma)
        }
        Err(_) => (8, disc_library::time_remap::ChromaSubsampling::Yuv420),
    }
}

fn h273_luma_weights(matrix: u16) -> (f64, f64, f64) {
    let (kr, kb) = match matrix {
        1 => (0.2126, 0.0722),
        4 => (0.30, 0.11),
        5 | 6 => (0.299, 0.114),
        7 => (0.212, 0.087),
        9 | 10 => (0.2627, 0.0593),
        _ => (0.2126, 0.0722),
    };
    (kr, 1.0 - kr - kb, kb)
}

fn rgb16_to_yuv420p_8bit(
    rgb: &[u16],
    width: usize,
    height: usize,
    matrix: u16,
    full_range: bool,
    workers: usize,
) -> R<(Vec<u8>, Vec<u8>, Vec<u8>)> {
    if width == 0 || height == 0 || width % 2 != 0 || height % 2 != 0 {
        return Err("8-bit YUV420 encoding requires positive even dimensions".into());
    }
    let count = width
        .checked_mul(height)
        .ok_or("YUV420 dimensions overflow")?;
    let chroma = count / 4;
    let mut y = vec![0u8; count];
    let mut cb = vec![0u8; chroma];
    let mut cr = vec![0u8; chroma];
    let (kr, kg, kb) = h273_luma_weights(matrix);
    let y_min = if full_range { 0.0 } else { 16.0 };
    let y_span = if full_range { 255.0 } else { 219.0 };
    let y_hi = if full_range { 255.0 } else { 235.0 };
    let c_span = if full_range { 255.0 } else { 224.0 };
    let c_lo = if full_range { 0.0 } else { 16.0 };
    let c_hi = if full_range { 255.0 } else { 240.0 };
    let cb_div = 2.0 * (1.0 - kb);
    let cr_div = 2.0 * (1.0 - kr);
    let cw = width / 2;

    let convert_band = |cy0: usize, y_band: &mut [u8], cb_band: &mut [u8], cr_band: &mut [u8]| {
        for (local_cy, (u_row, v_row)) in cb_band
            .chunks_exact_mut(cw)
            .zip(cr_band.chunks_exact_mut(cw))
            .enumerate()
        {
            let cy = cy0 + local_cy;
            let y_rows = &mut y_band[local_cy * width * 2..(local_cy + 1) * width * 2];
            for cx in 0..cw {
                let mut cb_sum = 0.0;
                let mut cr_sum = 0.0;
                for px in [2 * cx, 2 * cx + 1, width + 2 * cx, width + 2 * cx + 1] {
                    let at = (cy * width * 2 + px) * 3;
                    let r = f64::from(rgb[at]) / 65535.0;
                    let g = f64::from(rgb[at + 1]) / 65535.0;
                    let b = f64::from(rgb[at + 2]) / 65535.0;
                    let luma = kr * r + kg * g + kb * b;
                    y_rows[px] = (y_min + y_span * luma).round().clamp(y_min, y_hi) as u8;
                    cb_sum += (b - luma) / cb_div;
                    cr_sum += (r - luma) / cr_div;
                }
                u_row[cx] = (128.0 + c_span * (cb_sum * 0.25)).round().clamp(c_lo, c_hi) as u8;
                v_row[cx] = (128.0 + c_span * (cr_sum * 0.25)).round().clamp(c_lo, c_hi) as u8;
            }
        }
    };

    let threads = workers.max(1).min((height / 2).max(1));
    if height >= 32 && threads > 1 {
        let rows = (height / 2).div_ceil(threads).max(4);
        std::thread::scope(|scope| {
            for (i, ((y_band, cb_band), cr_band)) in y
                .chunks_mut(rows * width * 2)
                .zip(cb.chunks_mut(rows * cw))
                .zip(cr.chunks_mut(rows * cw))
                .enumerate()
            {
                scope.spawn(move || convert_band(i * rows, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y, &mut cb, &mut cr);
    }
    Ok((y, cb, cr))
}

#[allow(clippy::too_many_arguments)]
fn rgb16_to_yuv_planar_u16(
    rgb: &[u16],
    touched: &[bool],
    orig: Option<(&[u16], &[u16], &[u16])>,
    width: usize,
    height: usize,
    bit_depth: u8,
    chroma: disc_library::time_remap::ChromaSubsampling,
    matrix: u16,
    full_range: bool,
    workers: usize,
) -> R<(Vec<u16>, Vec<u16>, Vec<u16>)> {
    if !matches!(bit_depth, 8 | 10 | 12 | 16) {
        return Err(format!("Unsupported YUV target bit depth {bit_depth}"));
    }
    let (cw_u32, ch_u32) = chroma.chroma_dimensions(
        u32::try_from(width).map_err(|_| "Picture width overflow".to_string())?,
        u32::try_from(height).map_err(|_| "Picture height overflow".to_string())?,
    );
    let cw = cw_u32 as usize;
    let ch = ch_u32 as usize;
    let (sub_x, sub_y) = match chroma {
        disc_library::time_remap::ChromaSubsampling::Yuv420 => (2usize, 2usize),
        disc_library::time_remap::ChromaSubsampling::Yuv422 => (2usize, 1usize),
        disc_library::time_remap::ChromaSubsampling::Yuv444 => (1usize, 1usize),
    };
    let pixels = width
        .checked_mul(height)
        .ok_or("YUV luma dimensions overflow")?;
    let chroma_pixels = cw.checked_mul(ch).ok_or("YUV chroma dimensions overflow")?;

    let mut y_out = if let Some((oy, _, _)) = orig {
        if oy.len() == pixels {
            oy.to_vec()
        } else {
            vec![0u16; pixels]
        }
    } else {
        vec![0u16; pixels]
    };
    let mut cb_out = if let Some((_, ocb, _)) = orig {
        if ocb.len() == chroma_pixels {
            ocb.to_vec()
        } else {
            vec![0u16; chroma_pixels]
        }
    } else {
        vec![0u16; chroma_pixels]
    };
    let mut cr_out = if let Some((_, _, ocr)) = orig {
        if ocr.len() == chroma_pixels {
            ocr.to_vec()
        } else {
            vec![0u16; chroma_pixels]
        }
    } else {
        vec![0u16; chroma_pixels]
    };

    let has_exact_orig = orig.is_some_and(|(oy, ocb, ocr)| {
        oy.len() == pixels && ocb.len() == chroma_pixels && ocr.len() == chroma_pixels
    });

    let (kr, kg, kb) = h273_luma_weights(matrix);
    let max_val = f64::from((1u32 << u32::from(bit_depth)) - 1);
    let scale = f64::from(1u32 << u32::from(bit_depth - 8));
    let y_lo = if full_range { 0.0 } else { 16.0 * scale };
    let y_hi = if full_range { max_val } else { 235.0 * scale };
    let y_span = y_hi - y_lo;
    let c_lo = if full_range { 0.0 } else { 16.0 * scale };
    let c_hi = if full_range { max_val } else { 240.0 * scale };
    let c_span = c_hi - c_lo;
    let c_mid = if full_range {
        f64::from(1u32 << (u32::from(bit_depth) - 1))
    } else {
        128.0 * scale
    };
    let cb_div = 2.0 * (1.0 - kb);
    let cr_div = 2.0 * (1.0 - kr);

    let convert_band =
        |cy0: usize, y_band: &mut [u16], cb_band: &mut [u16], cr_band: &mut [u16]| {
            for (local_cy, (u_row, v_row)) in cb_band
                .chunks_exact_mut(cw)
                .zip(cr_band.chunks_exact_mut(cw))
                .enumerate()
            {
                let cy = cy0 + local_cy;
                let y0 = cy * sub_y;
                for cx in 0..cw {
                    let x0 = cx * sub_x;
                    let mut cell_touched = !has_exact_orig;
                    if !cell_touched {
                        for dy in 0..sub_y {
                            let py = (y0 + dy).min(height - 1);
                            for dx in 0..sub_x {
                                let px = (x0 + dx).min(width - 1);
                                if touched[py * width + px] {
                                    cell_touched = true;
                                    break;
                                }
                            }
                            if cell_touched {
                                break;
                            }
                        }
                    }
                    if !cell_touched {
                        continue;
                    }
                    let mut cb_sum = 0.0;
                    let mut cr_sum = 0.0;
                    let mut count = 0.0;
                    for dy in 0..sub_y {
                        let py = y0 + dy;
                        if py >= height {
                            continue;
                        }
                        let local_y_row = (local_cy * sub_y + dy) * width;
                        for dx in 0..sub_x {
                            let px = x0 + dx;
                            if px >= width {
                                continue;
                            }
                            let pidx = py * width + px;
                            let at = pidx * 3;
                            let r = f64::from(rgb[at]) / 65535.0;
                            let g = f64::from(rgb[at + 1]) / 65535.0;
                            let b = f64::from(rgb[at + 2]) / 65535.0;
                            let luma = kr * r + kg * g + kb * b;
                            if !has_exact_orig || touched[pidx] {
                                y_band[local_y_row + px] =
                                    (y_lo + y_span * luma).round().clamp(y_lo, y_hi) as u16;
                            }
                            cb_sum += (b - luma) / cb_div;
                            cr_sum += (r - luma) / cr_div;
                            count += 1.0;
                        }
                    }
                    if count > 0.0 {
                        u_row[cx] = (c_mid + c_span * (cb_sum / count))
                            .round()
                            .clamp(c_lo, c_hi) as u16;
                        v_row[cx] = (c_mid + c_span * (cr_sum / count))
                            .round()
                            .clamp(c_lo, c_hi) as u16;
                    }
                }
            }
        };

    let threads = workers.max(1).min(ch.max(1));
    if ch >= 16 && threads > 1 {
        let rows = ch.div_ceil(threads).max(4);
        std::thread::scope(|scope| {
            for (i, ((y_band, cb_band), cr_band)) in y_out
                .chunks_mut(rows * sub_y * width)
                .zip(cb_out.chunks_mut(rows * cw))
                .zip(cr_out.chunks_mut(rows * cw))
                .enumerate()
            {
                scope.spawn(move || convert_band(i * rows, y_band, cb_band, cr_band));
            }
        });
    } else {
        convert_band(0, &mut y_out, &mut cb_out, &mut cr_out);
    }

    Ok((y_out, cb_out, cr_out))
}

fn burn_mp4_encoder_config(
    width: u32,
    height: u32,
    fps: u32,
    bitrate_kbps: Option<u32>,
    total_bytes: u64,
    total_frames: usize,
) -> crate::media_pipeline::h264::H264EncoderConfig {
    let target_bitrate = bitrate_kbps.unwrap_or_else(|| {
        let secs = (total_frames as f64 / f64::from(fps.max(1))).max(0.1);
        (((total_bytes as f64 * 8.0) / secs / 1000.0).round() as u32).max(1_000)
    });
    crate::media_pipeline::h264::H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        target_bitrate,
    )
}

#[allow(clippy::too_many_arguments)]
fn burn_mp4_encoder_config_with_options(
    width: u32,
    height: u32,
    fps: u32,
    options: &BurnVideoOptions,
    total_bytes: u64,
    total_frames: usize,
    primaries: Option<u16>,
    transfer: Option<u16>,
    matrix: u16,
    full_range: bool,
) -> (
    crate::media_pipeline::h264::H264EncoderConfig,
    &'static str,
    Option<u32>,
    Option<u8>,
    u32,
) {
    use crate::media_pipeline::h264::RateControlMode;

    let mut cfg = burn_mp4_encoder_config(
        width,
        height,
        fps,
        options.bitrate_kbps,
        total_bytes,
        total_frames,
    );
    let effective_gop = options.gop.filter(|&g| g > 0).unwrap_or_else(|| fps.max(1));
    cfg.keyframe_interval = effective_gop;
    if effective_gop == 1 {
        cfg.all_intra = true;
    }

    let resolved_quality = options.quality.unwrap_or(20);
    let (rc_mode, rc_label, effective_bitrate, effective_quality) = match options.rate_control {
        BurnRateControl::Crf => {
            cfg.qp_min = 0;
            cfg.qp_max = 51;
            if let Some(kbps) = options.bitrate_kbps {
                cfg.max_bitrate_kbps = Some(kbps);
            }
            (
                RateControlMode::Crf {
                    crf: resolved_quality,
                },
                "crf",
                options.bitrate_kbps,
                Some(resolved_quality),
            )
        }
        BurnRateControl::Cqp => {
            cfg.qp_min = 0;
            cfg.qp_max = 51;
            (
                RateControlMode::Cqp {
                    qp: resolved_quality,
                },
                "cqp",
                None,
                Some(resolved_quality),
            )
        }
        BurnRateControl::Vbr => {
            cfg.qp_max = 51;
            (RateControlMode::Vbr, "vbr", Some(cfg.bitrate_kbps), None)
        }
        BurnRateControl::Cbr => {
            cfg.qp_max = 51;
            (RateControlMode::Cbr, "cbr", Some(cfg.bitrate_kbps), None)
        }
        BurnRateControl::Lossless => (RateControlMode::Lossless, "lossless", None, None),
        BurnRateControl::Auto => {
            if let Some(explicit_q) = options.quality {
                cfg.qp_min = 0;
                cfg.qp_max = 51;
                if let Some(kbps) = options.bitrate_kbps {
                    cfg.max_bitrate_kbps = Some(kbps);
                }
                (
                    RateControlMode::Crf { crf: explicit_q },
                    "crf",
                    options.bitrate_kbps,
                    Some(explicit_q),
                )
            } else {
                cfg.qp_max = 51;
                (RateControlMode::Vbr, "vbr", Some(cfg.bitrate_kbps), None)
            }
        }
    };
    cfg.rate_control = rc_mode;
    cfg.color_primaries = primaries.and_then(|v| u8::try_from(v).ok());
    cfg.transfer_characteristics = transfer.and_then(|v| u8::try_from(v).ok());
    cfg.matrix_coefficients = u8::try_from(matrix).ok();
    cfg.full_range = full_range;
    (
        cfg,
        rc_label,
        effective_bitrate,
        effective_quality,
        effective_gop,
    )
}

/// Decoded source picture preserving full native precision (8/10/12/16-bit)
/// and colourimetry before caption compositing.
struct DecodedBurnFrame {
    canvas: Canvas16,
    native_yuv: Option<(
        Vec<u16>,
        Vec<u16>,
        Vec<u16>,
        u8,
        disc_library::time_remap::ChromaSubsampling,
        u16,
        bool,
    )>,
    alpha: Option<Vec<u16>>,
}

/// Burn captions into every decoded frame of a recording, encode to MP4/MOV
/// using the product's in-house encoders while preserving high-bit-depth
/// precision (10/12-bit HEVC, 10-bit ProRes, 16-bit PNG) and honoring runtime
/// GOP, rate control, quality, bitrate, and multicore worker settings, carry
/// supported source audio tracks through unchanged, and optionally embed the
/// MP4 `sbtl`/`tx3g` timed-text subtitle track into the exact same container.
#[allow(clippy::too_many_arguments)]
fn burn_mp4(
    track: &LoadedTrack,
    video_path: &Path,
    staged_output: &Path,
    container_ext: &str,
    style: &Style,
    embed_subtitle: bool,
    options: &BurnVideoOptions,
    yolo: bool,
) -> R<InjectReport> {
    if same_path(video_path, staged_output) {
        return Err("The video and the output are the same file".into());
    }
    use crate::legacy_footage::hevc::{
        self, dec::HvccStreamDecoder, HevcPrecisionFrame, HevcPrecisionIntraEncoder,
    };
    use crate::media_pipeline::color;
    use crate::media_pipeline::h264::{BaselineH264Decoder, RateControlMode, RealH264Encoder};
    use crate::media_pipeline::mp4::{self, Mp4Brand};
    use crate::media_pipeline::prores;
    use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};

    let tracks = mp4::read_tracks(video_path)?;
    let video_track = tracks
        .iter()
        .find(|candidate| candidate.is_video())
        .ok_or("The video carries no picture track")?;
    let width = video_track.width.max(1);
    let height = video_track.height.max(1);
    let rate = modal_sample_duration(video_track)
        .map(|duration| (video_track.timescale.max(1), duration.max(1)))
        .unwrap_or((30, 1));
    let fps = (f64::from(rate.0) / f64::from(rate.1)).round().max(1.0) as u32;
    let total_frames = video_track.sizes.len();
    if total_frames == 0 {
        return Err("The video carries no frames".into());
    }
    let total_bytes: u64 = video_track.sizes.iter().map(|&s| u64::from(s)).sum();

    enum BurnDecoder {
        Avc(BaselineH264Decoder),
        HevcStream(HvccStreamDecoder),
        HevcPrecision(Vec<HevcPrecisionFrame>),
        ProRes,
        Still,
    }

    let (mut decoder, source_depth, source_chroma) = match video_track.codec.as_str() {
        "avc1" | "avc3" => (
            BurnDecoder::Avc(BaselineH264Decoder::from_avcc(&video_track.avcc_record)?),
            8u8,
            ChromaSubsampling::Yuv420,
        ),
        "hvc1" | "hev1" => {
            let (depth, chroma) = hevc_track_info(&video_track.avcc_record);
            let mut input_file = std::fs::File::open(video_path)
                .map_err(|error| format!("Cannot read video {}: {error}", video_path.display()))?;
            let first_sample = mp4::read_sample(&mut input_file, video_track, 0)?;
            let is_precision_exact =
                hevc::try_decode_hvcc_precision_exact(&video_track.avcc_record, &[first_sample])?
                    .is_some();
            if is_precision_exact || chroma != ChromaSubsampling::Yuv420 || depth > 10 {
                let mut samples = Vec::with_capacity(total_frames);
                for idx in 0..total_frames {
                    samples.push(mp4::read_sample(&mut input_file, video_track, idx)?);
                }
                let frames =
                    hevc::try_decode_hvcc_precision_exact(&video_track.avcc_record, &samples)?
                        .ok_or_else(|| {
                            format!(
                        "HEVC {depth}-bit {:?} bitstream could not be decoded at native precision",
                        chroma
                    )
                        })?;
                let actual_depth = frames.first().map_or(depth, |f| f.bit_depth);
                let actual_chroma = frames.first().map_or(chroma, |f| f.chroma);
                (
                    BurnDecoder::HevcPrecision(frames),
                    actual_depth,
                    actual_chroma,
                )
            } else {
                (
                    BurnDecoder::HevcStream(HvccStreamDecoder::from_hvcc(
                        &video_track.avcc_record,
                    )?),
                    depth,
                    chroma,
                )
            }
        }
        "apch" | "apcn" | "apcs" | "apco" => (BurnDecoder::ProRes, 10u8, ChromaSubsampling::Yuv422),
        "ap4h" | "ap4x" => (BurnDecoder::ProRes, 10u8, ChromaSubsampling::Yuv444),
        "png " => {
            let mut input_file = std::fs::File::open(video_path)
                .map_err(|error| format!("Cannot read video {}: {error}", video_path.display()))?;
            let sample0 = mp4::read_sample(&mut input_file, video_track, 0)?;
            let depth = if sample0.len() >= 25
                && &sample0[0..8] == b"\x89PNG\r\n\x1a\n"
                && &sample0[12..16] == b"IHDR"
            {
                sample0[24].clamp(8, 16)
            } else {
                8
            };
            (BurnDecoder::Still, depth, ChromaSubsampling::Yuv444)
        }
        "jpeg" | "mjpg" => (BurnDecoder::Still, 8u8, ChromaSubsampling::Yuv420),
        other => {
            return Err(format!(
                "The video codec {other} cannot be decoded for burned video output"
            ));
        }
    };

    let requested_depth = options.output_depth.unwrap_or(source_depth);
    let is_mov = matches!(container_ext, "mov" | "qt");
    let resolved_codec = match options.codec {
        BurnVideoCodec::Auto => {
            if is_mov {
                BurnVideoCodec::Png
            } else if requested_depth > 8 {
                BurnVideoCodec::Hevc
            } else {
                BurnVideoCodec::H264
            }
        }
        explicit => explicit,
    };

    let output_depth = match resolved_codec {
        BurnVideoCodec::H264 => {
            if requested_depth > 8 {
                return Err(format!(
                    "H.264 encoding supports 8-bit video only (resolved {requested_depth}-bit); use codec \"hevc\" for 10/12-bit MP4, \"prores\" or \"png\" for .mov, or set output_depth to 8"
                ));
            }
            if width % 2 != 0 || height % 2 != 0 {
                return Err(format!(
                    "H.264 burned MP4 output requires even picture dimensions, got {width}x{height}"
                ));
            }
            8u8
        }
        BurnVideoCodec::Hevc => {
            if !matches!(requested_depth, 8 | 10 | 12) {
                return Err(format!(
                    "HEVC burned output supports 8-, 10-, or 12-bit precision (got {requested_depth}-bit); choose output_depth 12 or codec \"png\" in .mov for 16-bit"
                ));
            }
            if width < 2 || height < 2 {
                return Err(format!(
                    "HEVC burned output requires dimensions of at least 2x2, got {width}x{height}"
                ));
            }
            requested_depth
        }
        BurnVideoCodec::ProRes | BurnVideoCodec::ProRes4444 | BurnVideoCodec::ProRes4444Xq => {
            if !is_mov {
                return Err(
                    "ProRes burned output requires a .mov output path; choose .mov or use codec \"hevc\" / \"h264\""
                        .into(),
                );
            }
            if let Some(explicit_depth @ (12 | 16)) = options.output_depth {
                return Err(format!(
                    "ProRes encodes 10-bit video and cannot preserve {explicit_depth}-bit output_depth; choose output_depth 10 or \"source\", or use codec \"png\""
                ));
            }
            if width < 16 || height < 16 || width % 2 != 0 || height % 2 != 0 {
                return Err(format!(
                    "ProRes burned output requires even dimensions of at least 16x16 (got {width}x{height})"
                ));
            }
            10u8
        }
        BurnVideoCodec::Png => {
            if !is_mov {
                return Err(
                    "QuickTime PNG burned output requires a .mov output path; choose .mov or use codec \"hevc\" / \"h264\""
                        .into(),
                );
            }
            requested_depth
        }
        BurnVideoCodec::Auto => unreachable!(),
    };

    let initial_vui = match &decoder {
        BurnDecoder::Avc(avc) => (
            avc.vui_primaries().map(u16::from),
            avc.vui_transfer().map(u16::from),
            avc.vui_matrix_coefficients().map(u16::from),
            avc.vui_full_range(),
        ),
        BurnDecoder::HevcPrecision(frames) => frames
            .first()
            .map(|f| {
                (
                    Some(f.color.primaries),
                    Some(f.color.transfer_characteristics),
                    Some(f.color.matrix_coefficients),
                    Some(f.color.full_range),
                )
            })
            .unwrap_or((None, None, None, None)),
        _ => (None, None, None, None),
    };
    let (base_primaries, base_transfer, base_matrix, base_full_range) =
        resolve_burn_colour(width, height, initial_vui, video_track.color_description);

    let timescale = i128::from(video_track.timescale.max(1));
    let mut tick: i128 = 0;
    let mut order: Vec<(i128, usize)> = video_track
        .sample_durations
        .iter()
        .enumerate()
        .map(|(index, &duration)| {
            let pts = tick
                + i128::from(
                    video_track
                        .composition_offsets
                        .get(index)
                        .copied()
                        .unwrap_or(0),
                );
            tick += i128::from(duration);
            (pts, index)
        })
        .collect();
    order.sort_by_key(|&(pts, _)| pts);

    let mut topology = crate::media_pipeline::active_topology(yolo);
    if options.workers > 0 {
        topology.default_workers = options.workers;
    }
    let effective_workers = topology.default_workers.max(1);

    let tags = crate::media_pipeline::MediaTags::default();
    let mut writer =
        mp4::Mp4Writer::create_exclusive(staged_output, width, height, fps, &tags, &[])?;
    let _ = writer.set_picture_rate(rate.0, rate.1);

    enum BurnEncoder {
        H264(Box<RealH264Encoder>),
        Hevc(
            Box<HevcPrecisionIntraEncoder>,
            ChromaSubsampling,
            ColorMetadata,
        ),
        ProRes(Box<prores::ProResEncoder>),
        Png,
    }

    let (
        mut encoder,
        codec_name,
        effective_rc,
        effective_bitrate,
        effective_quality,
        effective_gop,
        mut exec_device,
        mut exec_engine,
    ) = match resolved_codec {
        BurnVideoCodec::H264 => {
            let (enc_cfg, rc_label, eff_br, eff_q, eff_gop) = burn_mp4_encoder_config_with_options(
                width,
                height,
                fps,
                options,
                total_bytes,
                total_frames,
                base_primaries,
                base_transfer,
                base_matrix,
                base_full_range,
            );
            let enc = RealH264Encoder::with_config(enc_cfg);
            writer.set_video_config(enc.avcc_record());
            writer.set_color_info(
                base_primaries.unwrap_or(if base_matrix == 1 { 1 } else { 6 }),
                base_transfer.unwrap_or(if base_matrix == 1 { 1 } else { 6 }),
                base_matrix,
                base_full_range,
            );
            (
                BurnEncoder::H264(Box::new(enc)),
                "h264",
                rc_label,
                eff_br,
                eff_q,
                eff_gop,
                "cpu:0".to_string(),
                "owned-h264-cpu".to_string(),
            )
        }
        BurnVideoCodec::Hevc => {
            let target_chroma = match source_chroma {
                ChromaSubsampling::Yuv422 if width % 2 == 0 => ChromaSubsampling::Yuv422,
                ChromaSubsampling::Yuv444 => ChromaSubsampling::Yuv444,
                _ => {
                    if width % 2 == 0 && height % 2 == 0 {
                        ChromaSubsampling::Yuv420
                    } else {
                        ChromaSubsampling::Yuv444
                    }
                }
            };
            let color_meta = ColorMetadata {
                primaries: base_primaries.unwrap_or(if base_matrix == 9 {
                    9
                } else if base_matrix == 1 {
                    1
                } else {
                    6
                }),
                transfer_characteristics: base_transfer.unwrap_or(if base_matrix == 1 {
                    1
                } else {
                    6
                }),
                matrix_coefficients: base_matrix,
                full_range: base_full_range,
            };
            let auto_bitrate = {
                let secs = (total_frames as f64 / f64::from(fps.max(1))).max(0.1);
                (((total_bytes as f64 * 8.0) / secs / 1000.0).round() as u32).max(1_000)
            };
            let target_bitrate = options.bitrate_kbps.unwrap_or(auto_bitrate);
            let resolved_q = options.quality.unwrap_or(18);
            let (rc_mode, rc_label, eff_br, eff_q) = match options.rate_control {
                BurnRateControl::Lossless => (RateControlMode::Lossless, "lossless", None, None),
                BurnRateControl::Crf => (
                    RateControlMode::Crf { crf: resolved_q },
                    "crf",
                    options.bitrate_kbps,
                    Some(resolved_q),
                ),
                BurnRateControl::Cqp => (
                    RateControlMode::Cqp { qp: resolved_q },
                    "cqp",
                    None,
                    Some(resolved_q),
                ),
                BurnRateControl::Vbr => (RateControlMode::Vbr, "vbr", Some(target_bitrate), None),
                BurnRateControl::Cbr => (RateControlMode::Cbr, "cbr", Some(target_bitrate), None),
                BurnRateControl::Auto => {
                    if let Some(q) = options.quality {
                        (
                            RateControlMode::Crf { crf: q },
                            "crf",
                            options.bitrate_kbps,
                            Some(q),
                        )
                    } else if let Some(kbps) = options.bitrate_kbps {
                        (RateControlMode::Vbr, "vbr", Some(kbps), None)
                    } else {
                        (RateControlMode::Lossless, "lossless", None, None)
                    }
                }
            };
            let enc = HevcPrecisionIntraEncoder::with_rate_control(
                width as usize,
                height as usize,
                rate,
                output_depth,
                target_chroma,
                color_meta,
                target_bitrate,
                options.bitrate_kbps,
                rc_mode,
            )?;
            if is_mov {
                writer.set_brand(Mp4Brand::QuickTime);
            }
            writer.set_video_codec(*b"hvc1", *b"hvcC", enc.hvcc());
            writer.set_color_info(
                color_meta.primaries,
                color_meta.transfer_characteristics,
                color_meta.matrix_coefficients,
                color_meta.full_range,
            );
            (
                BurnEncoder::Hevc(Box::new(enc), target_chroma, color_meta),
                "hevc",
                rc_label,
                eff_br,
                eff_q,
                1u32,
                "cpu:0".to_string(),
                "owned-hevc-precision-cpu".to_string(),
            )
        }
        BurnVideoCodec::ProRes | BurnVideoCodec::ProRes4444 | BurnVideoCodec::ProRes4444Xq => {
            writer.set_brand(Mp4Brand::QuickTime);
            let primaries = base_primaries.unwrap_or(if base_matrix == 1 { 1 } else { 6 });
            let transfer = base_transfer.unwrap_or(if base_matrix == 1 { 1 } else { 6 });
            writer.set_color_info(primaries, transfer, base_matrix, base_full_range);
            let (profile, name) = match resolved_codec {
                BurnVideoCodec::ProRes4444 => (prores::ProResProfile::ProRes4444, "prores_4444"),
                BurnVideoCodec::ProRes4444Xq => {
                    (prores::ProResProfile::ProRes4444Xq, "prores_4444_xq")
                }
                _ => (prores::ProResProfile::Hq, "prores"),
            };
            let enc = prores::ProResEncoder::new(width as usize, height as usize, profile)
                .with_color(prores::ProResColorInfo {
                    primaries: u8::try_from(primaries).unwrap_or(1),
                    transfer: u8::try_from(transfer).unwrap_or(1),
                    matrix: u8::try_from(base_matrix).unwrap_or(1),
                    interlace_mode: 0,
                })
                .with_fps(rate);
            writer.set_video_codec(enc.fourcc(), [0; 4], Vec::new());
            (
                BurnEncoder::ProRes(Box::new(enc)),
                name,
                "intra",
                None,
                None,
                1u32,
                "cpu:0".to_string(),
                "owned-prores-cpu".to_string(),
            )
        }
        BurnVideoCodec::Png => {
            writer.set_brand(Mp4Brand::QuickTime);
            writer.set_video_codec(*b"png ", [0; 4], Vec::new());
            writer.set_video_sample_depth(if output_depth > 8 { 48 } else { 24 });
            if base_primaries.is_some() || base_transfer.is_some() {
                writer.set_color_info(
                    base_primaries.unwrap_or(2),
                    base_transfer.unwrap_or(2),
                    0,
                    true,
                );
            }
            (
                BurnEncoder::Png,
                "png",
                "lossless",
                None,
                None,
                1u32,
                "cpu:0".to_string(),
                "owned-png-cpu".to_string(),
            )
        }
        BurnVideoCodec::Auto => unreachable!(),
    };

    let mut report = InjectReport::default();
    copy_audio_tracks_to_mp4(&tracks, video_path, &mut writer, yolo, &mut report)?;
    if embed_subtitle {
        write_subtitle_track_to_mp4(track, width, height, &mut writer, &mut report)?;
    }

    let mut input_file = std::fs::File::open(video_path)
        .map_err(|error| format!("Cannot read video {}: {error}", video_path.display()))?;
    let mut next = 0usize;
    let mut pending: BTreeMap<usize, DecodedBurnFrame> = BTreeMap::new();
    let mut ready: std::collections::VecDeque<DecodedBurnFrame> = std::collections::VecDeque::new();
    let gop_frames = usize::try_from(effective_gop).unwrap_or(1).max(1);

    for (display_idx, (pts_ticks, target)) in order.into_iter().enumerate() {
        let timestamp_ms = if pts_ticks <= 0 {
            0u64
        } else {
            let ms = (pts_ticks * 1000 + timescale / 2) / timescale;
            u64::try_from(ms).unwrap_or(u64::MAX)
        };
        let mut decoded_frame = match &mut decoder {
            BurnDecoder::Avc(avc) => {
                while next <= target {
                    let sample = mp4::read_sample(&mut input_file, video_track, next)?;
                    let decoded = avc.decode_avcc_sample(&sample)?;
                    let vui = (
                        avc.vui_primaries().map(u16::from),
                        avc.vui_transfer().map(u16::from),
                        avc.vui_matrix_coefficients().map(u16::from),
                        avc.vui_full_range(),
                    );
                    let (_p, transfer, matrix, full_range) = resolve_burn_colour(
                        decoded.width as u32,
                        decoded.height as u32,
                        vui,
                        video_track.color_description,
                    );
                    let (r16, g16, b16) = color::yuv420p_matrix_to_rgb16(
                        &decoded.y,
                        &decoded.u,
                        &decoded.v,
                        decoded.width,
                        decoded.height,
                        8,
                        matrix,
                        full_range,
                        transfer,
                    )?;
                    let canvas = Canvas16::from_planar_rgb16(
                        u32::try_from(decoded.width)
                            .map_err(|_| "Picture width overflow".to_string())?,
                        u32::try_from(decoded.height)
                            .map_err(|_| "Picture height overflow".to_string())?,
                        output_depth,
                        &r16,
                        &g16,
                        &b16,
                    )?;
                    let _lease = reserve_budget(
                        (canvas.rgb.len() * std::mem::size_of::<u16>()) as u64 * 2,
                        "caption burn-in decode frame",
                        yolo,
                    )?;
                    pending.insert(
                        next,
                        DecodedBurnFrame {
                            canvas,
                            native_yuv: None,
                            alpha: None,
                        },
                    );
                    next += 1;
                }
                pending
                    .remove(&target)
                    .ok_or("Missing AVC presentation picture")?
            }
            BurnDecoder::HevcStream(hevc_dec) => {
                let convert_signal =
                    |pic: crate::legacy_footage::hevc::SignalPicture| -> R<DecodedBurnFrame> {
                        if pic.depth > 8 && output_depth <= 8 && options.output_depth.is_none() {
                            return Err(format!(
                                "Decoded HEVC picture carries {}-bit samples, which exceeds the 8-bit output depth",
                                pic.depth
                            ));
                        }
                        let (_p, transfer, matrix, full_range) = resolve_burn_colour(
                            pic.width as u32,
                            pic.height as u32,
                            pic.color,
                            video_track.color_description,
                        );
                        let (r16, g16, b16) = color::yuv420p_matrix_to_rgb16(
                            &pic.y, &pic.u, &pic.v, pic.width, pic.height, pic.depth, matrix,
                            full_range, transfer,
                        )?;
                        let canvas = Canvas16::from_planar_rgb16(
                            u32::try_from(pic.width)
                                .map_err(|_| "Picture width overflow".to_string())?,
                            u32::try_from(pic.height)
                                .map_err(|_| "Picture height overflow".to_string())?,
                            output_depth,
                            &r16,
                            &g16,
                            &b16,
                        )?;
                        Ok(DecodedBurnFrame {
                            canvas,
                            native_yuv: Some((
                                pic.y,
                                pic.u,
                                pic.v,
                                pic.depth,
                                ChromaSubsampling::Yuv420,
                                matrix,
                                full_range,
                            )),
                            alpha: None,
                        })
                    };
                while ready.is_empty() && next < total_frames {
                    let sample = mp4::read_sample(&mut input_file, video_track, next)?;
                    for pic in hevc_dec.push_signal(&sample)? {
                        ready.push_back(convert_signal(pic)?);
                    }
                    next += 1;
                }
                if ready.is_empty() {
                    for pic in hevc_dec.flush_signal() {
                        ready.push_back(convert_signal(pic)?);
                    }
                }
                ready
                    .pop_front()
                    .ok_or("Missing HEVC presentation picture")?
            }
            BurnDecoder::HevcPrecision(frames) => {
                let frame = frames
                    .get(target)
                    .ok_or("Missing precision HEVC presentation picture")?;
                let (sub_x, sub_y) = match frame.chroma {
                    ChromaSubsampling::Yuv420 => (true, true),
                    ChromaSubsampling::Yuv422 => (true, false),
                    ChromaSubsampling::Yuv444 => (false, false),
                };
                let (r16, g16, b16) = color::yuv_planar_matrix_to_rgb16(
                    &frame.y,
                    &frame.cb,
                    &frame.cr,
                    frame.width,
                    frame.height,
                    sub_x,
                    sub_y,
                    false,
                    frame.bit_depth,
                    frame.color.matrix_coefficients,
                    frame.color.full_range,
                    Some(frame.color.transfer_characteristics),
                )?;
                let canvas = Canvas16::from_planar_rgb16(
                    u32::try_from(frame.width).map_err(|_| "Picture width overflow".to_string())?,
                    u32::try_from(frame.height)
                        .map_err(|_| "Picture height overflow".to_string())?,
                    output_depth,
                    &r16,
                    &g16,
                    &b16,
                )?;
                DecodedBurnFrame {
                    canvas,
                    native_yuv: Some((
                        frame.y.clone(),
                        frame.cb.clone(),
                        frame.cr.clone(),
                        frame.bit_depth,
                        frame.chroma,
                        frame.color.matrix_coefficients,
                        frame.color.full_range,
                    )),
                    alpha: None,
                }
            }
            BurnDecoder::ProRes => {
                let sample = mp4::read_sample(&mut input_file, video_track, target)?;
                let decoded = prores::decode_prores_frame(&sample)?;
                let vui = (
                    Some(u16::from(decoded.color.primaries)),
                    Some(u16::from(decoded.color.transfer)),
                    Some(u16::from(decoded.color.matrix)),
                    Some(false),
                );
                let (_p, transfer, matrix, full_range) = resolve_burn_colour(
                    decoded.width as u32,
                    decoded.height as u32,
                    vui,
                    video_track.color_description,
                );
                let is_444 = decoded.chroma_format == 3;
                let (r16, g16, b16) = color::yuv_planar_matrix_to_rgb16(
                    &decoded.y10,
                    &decoded.cb10,
                    &decoded.cr10,
                    decoded.width,
                    decoded.height,
                    !is_444,
                    false,
                    false,
                    10,
                    matrix,
                    full_range,
                    transfer,
                )?;
                let canvas = Canvas16::from_planar_rgb16(
                    u32::try_from(decoded.width)
                        .map_err(|_| "Picture width overflow".to_string())?,
                    u32::try_from(decoded.height)
                        .map_err(|_| "Picture height overflow".to_string())?,
                    output_depth,
                    &r16,
                    &g16,
                    &b16,
                )?;
                DecodedBurnFrame {
                    canvas,
                    native_yuv: Some((
                        decoded.y10,
                        decoded.cb10,
                        decoded.cr10,
                        10,
                        if is_444 {
                            ChromaSubsampling::Yuv444
                        } else {
                            ChromaSubsampling::Yuv422
                        },
                        matrix,
                        full_range,
                    )),
                    alpha: decoded.alpha16,
                }
            }
            BurnDecoder::Still => {
                let sample = mp4::read_sample(&mut input_file, video_track, target)?;
                let frame = crate::color_scopes::decode_still_picture(video_path, &sample, true)?.0;
                let mut canvas = Canvas16::from_video_frame(&frame)?;
                canvas.depth = output_depth;
                DecodedBurnFrame {
                    canvas,
                    native_yuv: None,
                    alpha: frame.alpha,
                }
            }
        };

        let _lease = reserve_budget(
            (decoded_frame.canvas.rgb.len() * std::mem::size_of::<u16>()) as u64 * 4,
            "caption burn-in frame",
            yolo,
        )?;
        let visible = track.visible_at(timestamp_ms);
        let _ = render_cues_16(&mut decoded_frame.canvas, style, &visible)?;

        match &mut encoder {
            BurnEncoder::H264(enc) => {
                let (y, u, v) = rgb16_to_yuv420p_8bit(
                    &decoded_frame.canvas.rgb,
                    decoded_frame.canvas.width as usize,
                    decoded_frame.canvas.height as usize,
                    base_matrix,
                    base_full_range,
                    effective_workers,
                )?;
                let is_key = display_idx == 0 || display_idx % gop_frames == 0;
                let pts_us = timestamp_ms.saturating_mul(1_000);
                let (encoded, exec_receipt) =
                    enc.try_encode_yuv420p(&topology, &y, &u, &v, pts_us, is_key)?;
                exec_device = exec_receipt.device_id;
                exec_engine = exec_receipt.engine;
                writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
            }
            BurnEncoder::Hevc(enc, target_chroma, color_meta) => {
                let exact_orig = decoded_frame.native_yuv.as_ref().and_then(
                    |(oy, ocb, ocr, odepth, ochroma, omatrix, ofull)| {
                        if *odepth == output_depth
                            && *ochroma == *target_chroma
                            && *omatrix == color_meta.matrix_coefficients
                            && *ofull == color_meta.full_range
                        {
                            Some((oy.as_slice(), ocb.as_slice(), ocr.as_slice()))
                        } else {
                            None
                        }
                    },
                );
                let (y_u16, cb_u16, cr_u16) = rgb16_to_yuv_planar_u16(
                    &decoded_frame.canvas.rgb,
                    &decoded_frame.canvas.touched,
                    exact_orig,
                    decoded_frame.canvas.width as usize,
                    decoded_frame.canvas.height as usize,
                    output_depth,
                    *target_chroma,
                    color_meta.matrix_coefficients,
                    color_meta.full_range,
                    effective_workers,
                )?;
                let yuv_pic = YuvPicture::new(
                    decoded_frame.canvas.width,
                    decoded_frame.canvas.height,
                    output_depth,
                    *target_chroma,
                    *color_meta,
                    y_u16,
                    cb_u16,
                    cr_u16,
                    None,
                )
                .map_err(|error| error.to_string())?;
                let (sample, _qp) = enc.encode_idr_hvcc_rc(&yuv_pic)?;
                writer.write_video_sample(&sample, true)?;
            }
            BurnEncoder::ProRes(enc) => {
                if enc.profile.is_444() {
                    let (y10, cb10, cr10) = rgb16_to_yuv_planar_u16(
                        &decoded_frame.canvas.rgb,
                        &decoded_frame.canvas.touched,
                        None,
                        decoded_frame.canvas.width as usize,
                        decoded_frame.canvas.height as usize,
                        10,
                        ChromaSubsampling::Yuv444,
                        base_matrix,
                        base_full_range,
                        effective_workers,
                    )?;
                    let y12: Vec<u16> = y10.iter().map(|&v| v << 2).collect();
                    let cb12: Vec<u16> = cb10.iter().map(|&v| v << 2).collect();
                    let cr12: Vec<u16> = cr10.iter().map(|&v| v << 2).collect();
                    let sample = match decoded_frame.alpha.as_deref() {
                        Some(alpha16) => {
                            enc.encode_yuv444p12_alpha(&y12, &cb12, &cr12, Some(alpha16), 2)?
                        }
                        None => enc.encode_yuv444p12_alpha(&y12, &cb12, &cr12, None, 0)?,
                    };
                    writer.write_video_sample(&sample, true)?;
                } else {
                    let (y10, cb10, cr10) = rgb16_to_yuv_planar_u16(
                        &decoded_frame.canvas.rgb,
                        &decoded_frame.canvas.touched,
                        None,
                        decoded_frame.canvas.width as usize,
                        decoded_frame.canvas.height as usize,
                        10,
                        ChromaSubsampling::Yuv422,
                        base_matrix,
                        base_full_range,
                        effective_workers,
                    )?;
                    let sample = enc.encode_yuv422p10(&y10, &cb10, &cr10)?;
                    writer.write_video_sample(&sample, true)?;
                }
            }
            BurnEncoder::Png => {
                let frame = decoded_frame.canvas.to_video_frame(
                    decoded_frame.alpha,
                    base_primaries,
                    base_transfer,
                    Some(base_matrix),
                );
                let png = crate::color_scopes::media::encode_png(&frame)?;
                writer.write_video_sample(&png, true)?;
            }
        }
        report.video_samples += 1;
    }

    writer.finish()?;
    report.picture_rate = Some(rate);
    report.codec = Some(codec_name);
    report.source_bit_depth = Some(source_depth);
    report.bit_depth = Some(output_depth);
    report.rate_control = Some(effective_rc);
    report.bitrate_kbps = effective_bitrate;
    report.quality = effective_quality;
    report.gop = Some(effective_gop);
    report.workers = Some(effective_workers);
    report.execution_device = Some(exec_device);
    report.execution_engine = Some(exec_engine);
    Ok(report)
}

// ---------------------------------------------------------------------------
// Live incoming capture packet burn-in
// ---------------------------------------------------------------------------

/// Execution context for live caption burn-in actions so status responses
/// truthfully describe whether a persistent runtime holds the session in memory
/// or a one-shot CLI process is operating on durable persisted session state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LiveRuntimeMode {
    PersistentServer,
    InProcess,
    PersistedCli,
}

impl LiveRuntimeMode {
    pub fn word(self) -> &'static str {
        match self {
            LiveRuntimeMode::PersistentServer => "server",
            LiveRuntimeMode::InProcess => "in_process",
            LiveRuntimeMode::PersistedCli => "persisted",
        }
    }

    pub fn capture_attached(self) -> bool {
        matches!(
            self,
            LiveRuntimeMode::PersistentServer | LiveRuntimeMode::InProcess
        )
    }
}

/// Runtime configuration for a live capture caption burn-in session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct LiveCaptionConfig {
    pub style: Style,
    pub cea_channel: String,
    pub burn_in: bool,
    pub embed_subtitle: bool,
    pub sidecars: Vec<String>,
    pub sidecar_dir: Option<PathBuf>,
    pub output: Option<PathBuf>,
    pub embedded_output: Option<PathBuf>,
    pub strip_metadata: bool,
    pub overwrite: bool,
    pub yolo: bool,
}

/// One ordered incremental live ingest or counter-sync record appended to the
/// durable NDJSON journal (`DISC_LIBRARY_DATA/live_caption_session.journal`).
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
enum PersistedJournalEntry {
    Cea608 {
        channel: u8,
        payload_hex: String,
        pts_ms: u64,
    },
    Cea708 {
        service: u8,
        payload_hex: String,
        pts_ms: u64,
    },
    SeiTriplets {
        triplets_hex: String,
        pts_ms: u64,
    },
    LiveCue {
        start_ms: u64,
        end_ms: u64,
        text: String,
    },
    Counters {
        last_pts_ms: u64,
        frames_processed: u64,
        frames_burned: u64,
        glyphs_burned: u64,
    },
}

/// One framed journal line bound to a specific session instance and monotonic
/// revision so crash recovery and incremental tail-reads are idempotent.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedJournalRecord {
    session_id: u64,
    revision: u64,
    entry: PersistedJournalEntry,
}

/// Lossless snapshot of the live CEA-608, CEA-708/DTVCC, and SEI assembly
/// decoders stored inside a checkpoint so reloading never replays historical
/// packet logs.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedDecoderState {
    cea608: [captions_engine::Cea608Snapshot; 4],
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    cea708: BTreeMap<u8, (captions_engine::Cea708Snapshot, u64)>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    dtvcc_buf: Vec<u8>,
    #[serde(default)]
    dtvcc_expected: usize,
    #[serde(default)]
    dtvcc_pts_ms: u64,
}

/// Durable on-disk checkpoint of an active live caption session under
/// `DISC_LIBRARY_DATA/live_caption_session.json`.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedLiveSession {
    #[serde(default)]
    session_id: u64,
    #[serde(default)]
    checkpoint_seq: u64,
    config: LiveCaptionConfig,
    source_path: Option<PathBuf>,
    #[serde(default)]
    source_kind: Option<TrackKind>,
    #[serde(default)]
    decoder_state: Option<PersistedDecoderState>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    completed_cues: Vec<LoadedCue>,
    /// Legacy full-history event log retained solely for one-time migration of
    /// pre-journal snapshots on disk; never populated by new checkpoints.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    ingest_log: Vec<PersistedJournalEntry>,
    #[serde(default)]
    packets_ingested: u64,
    last_pts_ms: u64,
    frames_processed: u64,
    frames_burned: u64,
    glyphs_burned: u64,
    revision: u64,
}

/// Fixed-size O(1) metadata stamp stored under
/// `DISC_LIBRARY_DATA/live_caption_session.meta` so callers detect external
/// session replacement or compaction without reading or parsing the full
/// checkpoint file.
#[derive(Clone, Debug, Serialize, Deserialize)]
struct PersistedSessionMeta {
    session_id: u64,
    checkpoint_seq: u64,
    checkpoint_bytes: u64,
    revision: u64,
}

/// Proof token representing ownership of the cross-process live session store
/// lock (`DISC_LIBRARY_DATA/live_caption_session.lock`).
///
/// Strict global lock hierarchy across all live caption paths (NEVER acquire a
/// lower-numbered lock while holding a higher-numbered lock):
///   1. `LiveSessionStoreLock` (`lock_live_session_store()`)
///   2. `Arc<Mutex<LiveCaptionSession>>` (per-session mutex)
///   3. `ACTIVE_LIVE_SESSION` (`live_session_slot()`, leaf pointer swap/clone)
struct LiveSessionStoreLock {
    _file: std::fs::File,
}

fn next_live_session_id() -> u64 {
    static SESSION_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    let seq = SESSION_SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    let nanos = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0);
    let pid = u64::from(std::process::id());
    let mixed = nanos ^ pid.rotate_left(21) ^ seq.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    mixed.max(1)
}

fn encode_hex_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for byte in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{byte:02x}");
    }
    out
}

fn live_session_state_path() -> PathBuf {
    crate::queue::home().join("live_caption_session.json")
}

fn live_session_journal_path() -> PathBuf {
    crate::queue::home().join("live_caption_session.journal")
}

fn live_session_meta_path() -> PathBuf {
    crate::queue::home().join("live_caption_session.meta")
}

fn live_session_lock_path() -> PathBuf {
    crate::queue::home().join("live_caption_session.lock")
}

fn ensure_not_symlink(path: &Path) -> R<()> {
    if std::fs::symlink_metadata(path).is_ok_and(|meta| meta.file_type().is_symlink()) {
        return Err(format!("{} must not be a symbolic link", path.display()));
    }
    Ok(())
}

fn lock_live_session_store() -> R<LiveSessionStoreLock> {
    let dir = crate::queue::home();
    std::fs::create_dir_all(&dir).map_err(|error| error.to_string())?;
    let lock_path = live_session_lock_path();
    let state_path = live_session_state_path();
    let journal_path = live_session_journal_path();
    let meta_path = live_session_meta_path();
    for guarded in [&lock_path, &state_path, &journal_path, &meta_path] {
        ensure_not_symlink(guarded)?;
    }
    let lock = std::fs::File::options()
        .create(true)
        .read(true)
        .write(true)
        .open(&lock_path)
        .map_err(|error| error.to_string())?;
    lock.lock().map_err(|error| error.to_string())?;
    Ok(LiveSessionStoreLock { _file: lock })
}

fn read_session_meta_locked(_store: &LiveSessionStoreLock) -> R<Option<PersistedSessionMeta>> {
    let path = live_session_meta_path();
    match std::fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!("{} must not be a symbolic link", path.display()));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("Cannot inspect {}: {error}", path.display())),
    }
    let raw = match std::fs::read(&path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("Cannot read {}: {error}", path.display())),
    };
    Ok(serde_json::from_slice(&raw).ok())
}

fn write_checkpoint_snapshot_locked(
    _store: &LiveSessionStoreLock,
    snapshot: &PersistedLiveSession,
    yolo: bool,
) -> R<(PathBuf, u64)> {
    let state_path = live_session_state_path();
    let journal_path = live_session_journal_path();
    let meta_path = live_session_meta_path();
    ensure_not_symlink(&state_path)?;
    ensure_not_symlink(&journal_path)?;
    ensure_not_symlink(&meta_path)?;

    let bytes = serde_json::to_vec(snapshot)
        .map_err(|error| format!("Cannot serialize live caption session: {error}"))?;
    let _lease = reserve_budget(bytes.len() as u64, "live caption session checkpoint", yolo)?;
    let written = staged_write(&state_path, &bytes, "live caption session", true)?;

    // Truncate the append-only journal now that the checkpoint captures all
    // state up to `snapshot.revision`. If the process were to crash before
    // truncation, journal replay skips records with `revision <= snapshot.revision`.
    let journal_file = std::fs::OpenOptions::new()
        .create(true)
        .write(true)
        .truncate(true)
        .open(&journal_path)
        .map_err(|error| {
            format!(
                "Cannot reset live caption journal {}: {error}",
                journal_path.display()
            )
        })?;
    drop(journal_file);

    let meta = PersistedSessionMeta {
        session_id: snapshot.session_id,
        checkpoint_seq: snapshot.checkpoint_seq,
        checkpoint_bytes: written,
        revision: snapshot.revision,
    };
    let meta_bytes = serde_json::to_vec(&meta)
        .map_err(|error| format!("Cannot serialize live caption metadata: {error}"))?;
    let _ = staged_write(&meta_path, &meta_bytes, "live caption metadata", true)?;
    Ok((state_path, written))
}

fn append_journal_records_locked(
    _store: &LiveSessionStoreLock,
    records: &[PersistedJournalRecord],
    yolo: bool,
) -> R<u64> {
    if records.is_empty() {
        return Ok(0);
    }
    let journal_path = live_session_journal_path();
    ensure_not_symlink(&journal_path)?;
    let mut buf = Vec::with_capacity(records.len() * 128);
    for record in records {
        serde_json::to_writer(&mut buf, record)
            .map_err(|error| format!("Cannot serialize live caption journal record: {error}"))?;
        buf.push(b'\n');
    }
    let _lease = reserve_budget(buf.len() as u64, "live caption journal append", yolo)?;
    let mut file = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&journal_path)
        .map_err(|error| {
            format!(
                "Cannot open live caption journal {}: {error}",
                journal_path.display()
            )
        })?;
    file.write_all(&buf).map_err(|error| {
        format!(
            "Cannot append to live caption journal {}: {error}",
            journal_path.display()
        )
    })?;
    Ok(buf.len() as u64)
}

fn journal_file_len_locked(_store: &LiveSessionStoreLock) -> R<u64> {
    let journal_path = live_session_journal_path();
    match std::fs::symlink_metadata(&journal_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!(
                    "{} must not be a symbolic link",
                    journal_path.display()
                ));
            }
            Ok(meta.len())
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(0),
        Err(error) => Err(format!(
            "Cannot inspect live caption journal {}: {error}",
            journal_path.display()
        )),
    }
}

fn read_journal_tail_locked(
    _store: &LiveSessionStoreLock,
    from_offset: u64,
    yolo: bool,
) -> R<(Vec<PersistedJournalRecord>, u64)> {
    let journal_path = live_session_journal_path();
    let file_len = journal_file_len_locked(_store)?;
    if file_len <= from_offset {
        return Ok((Vec::new(), file_len));
    }
    let delta = file_len - from_offset;
    let _lease = reserve_budget(delta, "live caption journal tail read", yolo)?;
    let mut file = std::fs::File::open(&journal_path).map_err(|error| {
        format!(
            "Cannot read live caption journal {}: {error}",
            journal_path.display()
        )
    })?;
    file.seek(SeekFrom::Start(from_offset)).map_err(|error| {
        format!(
            "Cannot seek live caption journal {}: {error}",
            journal_path.display()
        )
    })?;
    let mut buf = Vec::with_capacity(usize::try_from(delta).unwrap_or(0));
    file.take(delta).read_to_end(&mut buf).map_err(|error| {
        format!(
            "Cannot read live caption journal {}: {error}",
            journal_path.display()
        )
    })?;
    // Consume only complete newline-terminated records so an interrupted write
    // never drops or corrupts trailing state.
    let complete_len = buf
        .iter()
        .rposition(|&b| b == b'\n')
        .map(|idx| idx + 1)
        .unwrap_or(0);
    let mut records = Vec::new();
    for line in buf[..complete_len].split(|&b| b == b'\n') {
        if line.is_empty() {
            continue;
        }
        if let Ok(record) = serde_json::from_slice::<PersistedJournalRecord>(line) {
            records.push(record);
        }
    }
    Ok((records, from_offset.saturating_add(complete_len as u64)))
}

fn load_persisted_live_session_locked(
    store: &LiveSessionStoreLock,
) -> R<Option<(LiveCaptionSession, PathBuf)>> {
    let path = live_session_state_path();
    let checkpoint_bytes = match std::fs::symlink_metadata(&path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                return Err(format!("{} must not be a symbolic link", path.display()));
            }
            meta.len()
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("Cannot inspect {}: {error}", path.display())),
    };
    let _read_lease = reserve_budget(checkpoint_bytes, "live caption checkpoint load", false).ok();
    let raw = std::fs::read(&path).map_err(|error| {
        format!(
            "Cannot read live caption session {}: {error}",
            path.display()
        )
    })?;
    let snapshot: PersistedLiveSession = serde_json::from_slice(&raw)
        .map_err(|error| format!("Invalid live caption session {}: {error}", path.display()))?;
    let yolo = snapshot.config.yolo;
    drop(_read_lease);

    let mut session = LiveCaptionSession::new(snapshot.config, snapshot.source_path.as_deref())?;
    session.persisted = true;
    session.persisted_path = Some(path.clone());
    session.session_id = if snapshot.session_id == 0 {
        1
    } else {
        snapshot.session_id
    };
    session.checkpoint_seq = if snapshot.checkpoint_seq == 0 {
        1
    } else {
        snapshot.checkpoint_seq
    };
    session.checkpoint_bytes = checkpoint_bytes;
    if let Some(kind) = snapshot.source_kind {
        session.source_kind = kind;
    }

    if let Some(decoder_state) = snapshot.decoder_state {
        // Direct O(1) decoder-state restore with zero historical event replay.
        session.cea608 = [
            captions_engine::Cea608::from_snapshot(&decoder_state.cea608[0])?,
            captions_engine::Cea608::from_snapshot(&decoder_state.cea608[1])?,
            captions_engine::Cea608::from_snapshot(&decoder_state.cea608[2])?,
            captions_engine::Cea608::from_snapshot(&decoder_state.cea608[3])?,
        ];
        session.cea708.clear();
        for (service, (snap708, last_ts)) in decoder_state.cea708 {
            session.cea708.insert(
                service,
                (captions_engine::Cea708::from_snapshot(&snap708)?, last_ts),
            );
        }
        session.dtvcc_buf = decoder_state.dtvcc_buf;
        session.dtvcc_expected = decoder_state.dtvcc_expected;
        session.dtvcc_pts_ms = decoder_state.dtvcc_pts_ms;
        session.completed_cues = snapshot.completed_cues;
        session.packets_ingested = snapshot.packets_ingested;
    } else if !snapshot.ingest_log.is_empty() {
        // One-time backward-compatible migration for legacy pre-journal snapshots.
        session.replaying = true;
        for entry in &snapshot.ingest_log {
            session.apply_journal_entry_inner(entry);
        }
        session.replaying = false;
    }

    session.last_pts_ms = session.last_pts_ms.max(snapshot.last_pts_ms);
    session.frames_processed = snapshot.frames_processed;
    session.frames_burned = snapshot.frames_burned;
    session.glyphs_burned = snapshot.glyphs_burned;
    session.revision = snapshot.revision;

    // Apply only incremental journal records appended after the checkpoint.
    let (tail_records, tail_offset) = read_journal_tail_locked(store, 0, yolo)?;
    for record in &tail_records {
        session.apply_journal_record(record);
    }
    session.journal_offset = tail_offset;
    #[cfg(test)]
    {
        session.test_checkpoint_loads = session.test_checkpoint_loads.saturating_add(1);
        if !tail_records.is_empty() {
            session.test_journal_tail_reads = session.test_journal_tail_reads.saturating_add(1);
        }
    }
    Ok(Some((session, path)))
}

fn clear_persisted_live_session_locked(_store: &LiveSessionStoreLock) -> R<()> {
    for path in [
        live_session_state_path(),
        live_session_journal_path(),
        live_session_meta_path(),
    ] {
        match std::fs::symlink_metadata(&path) {
            Ok(meta) => {
                if meta.file_type().is_symlink() {
                    return Err(format!("{} must not be a symbolic link", path.display()));
                }
                std::fs::remove_file(&path)
                    .map_err(|error| format!("Cannot remove {}: {error}", path.display()))?;
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(format!("Cannot inspect {}: {error}", path.display())),
        }
    }
    Ok(())
}

impl Default for LiveCaptionConfig {
    fn default() -> Self {
        Self {
            style: Style::default(),
            cea_channel: "cc1".to_string(),
            burn_in: true,
            embed_subtitle: false,
            sidecars: Vec::new(),
            sidecar_dir: None,
            output: None,
            embedded_output: None,
            strip_metadata: true,
            overwrite: false,
            yolo: false,
        }
    }
}

/// Stateful live caption decoder and capture-packet burner.
///
/// Connects incoming live capture video frames/packets (`StudioSession`,
/// `PacketSink`, `recorder`) and live incoming CEA-608/708 / SEI caption
/// packets (`NetworkStreamFrameSource`, RPC/CLI `live_ingest`) into one
/// live burn-in, embedded-subtitle, and sidecar pipeline.
pub struct LiveCaptionSession {
    pub config: LiveCaptionConfig,
    source_path: Option<PathBuf>,
    source_kind: TrackKind,
    preloaded_cues: Vec<LoadedCue>,
    completed_cues: Vec<LoadedCue>,
    replaying: bool,
    persisted: bool,
    persisted_path: Option<PathBuf>,
    session_id: u64,
    checkpoint_seq: u64,
    checkpoint_bytes: u64,
    journal_offset: u64,
    revision: u64,
    last_counted_pts_ms: Option<u64>,
    cea608: [captions_engine::Cea608; 4],
    cea708: BTreeMap<u8, (captions_engine::Cea708, u64)>,
    dtvcc_buf: Vec<u8>,
    dtvcc_expected: usize,
    dtvcc_pts_ms: u64,
    last_pts_ms: u64,
    packets_ingested: u64,
    frames_processed: u64,
    frames_burned: u64,
    glyphs_burned: u64,
    #[cfg(test)]
    test_journal_appends: u64,
    #[cfg(test)]
    test_journal_tail_reads: u64,
    #[cfg(test)]
    test_checkpoint_writes: u64,
    #[cfg(test)]
    test_checkpoint_loads: u64,
    #[cfg(test)]
    test_bytes_written: u64,
}

impl LiveCaptionSession {
    /// Start a live caption session, optionally preloading cues from a sidecar
    /// or CEA capture dump.
    pub fn new(config: LiveCaptionConfig, source: Option<&Path>) -> R<Self> {
        let (source_kind, preloaded_cues) = if let Some(path) = source {
            let track = load_track(path, &config.cea_channel)?;
            (track.kind, track.cues)
        } else {
            let kind = if config.cea_channel == "708" {
                TrackKind::Cea708
            } else {
                TrackKind::Cea608
            };
            (kind, Vec::new())
        };
        Ok(Self {
            config,
            source_path: source.map(Path::to_path_buf),
            source_kind,
            preloaded_cues,
            completed_cues: Vec::new(),
            replaying: false,
            persisted: false,
            persisted_path: None,
            session_id: next_live_session_id(),
            checkpoint_seq: 1,
            checkpoint_bytes: 0,
            journal_offset: 0,
            revision: 1,
            last_counted_pts_ms: None,
            cea608: [
                captions_engine::Cea608::new(1),
                captions_engine::Cea608::new(2),
                captions_engine::Cea608::new(1),
                captions_engine::Cea608::new(2),
            ],
            cea708: BTreeMap::new(),
            dtvcc_buf: Vec::new(),
            dtvcc_expected: 0,
            dtvcc_pts_ms: 0,
            last_pts_ms: 0,
            packets_ingested: 0,
            frames_processed: 0,
            frames_burned: 0,
            glyphs_burned: 0,
            #[cfg(test)]
            test_journal_appends: 0,
            #[cfg(test)]
            test_journal_tail_reads: 0,
            #[cfg(test)]
            test_checkpoint_writes: 0,
            #[cfg(test)]
            test_checkpoint_loads: 0,
            #[cfg(test)]
            test_bytes_written: 0,
        })
    }

    fn build_checkpoint_snapshot(&self, next_checkpoint_seq: u64) -> PersistedLiveSession {
        let cea708 = self
            .cea708
            .iter()
            .map(|(&service, (dec, last_ts))| (service, (dec.snapshot(), *last_ts)))
            .collect();
        PersistedLiveSession {
            session_id: self.session_id,
            checkpoint_seq: next_checkpoint_seq,
            config: self.config.clone(),
            source_path: self.source_path.clone(),
            source_kind: Some(self.source_kind),
            decoder_state: Some(PersistedDecoderState {
                cea608: [
                    self.cea608[0].snapshot(),
                    self.cea608[1].snapshot(),
                    self.cea608[2].snapshot(),
                    self.cea608[3].snapshot(),
                ],
                cea708,
                dtvcc_buf: self.dtvcc_buf.clone(),
                dtvcc_expected: self.dtvcc_expected,
                dtvcc_pts_ms: self.dtvcc_pts_ms,
            }),
            completed_cues: self.completed_cues.clone(),
            ingest_log: Vec::new(),
            packets_ingested: self.packets_ingested,
            last_pts_ms: self.last_pts_ms,
            frames_processed: self.frames_processed,
            frames_burned: self.frames_burned,
            glyphs_burned: self.glyphs_burned,
            revision: self.revision,
        }
    }

    /// Geometric (amortized O(1)) compaction policy: compact once the
    /// append-only journal grows to 4x the current checkpoint size (with a
    /// 4 KiB minimum so short bursts stay append-only). Amortized write
    /// amplification stays <= 1.25x with zero artificial caps on packet count,
    /// cue count, or session length.
    fn should_compact(&self) -> bool {
        let trigger = self.checkpoint_bytes.saturating_mul(4).max(4096);
        self.journal_offset >= trigger
    }

    fn apply_journal_entry_inner(&mut self, entry: &PersistedJournalEntry) {
        match entry {
            PersistedJournalEntry::Cea608 {
                channel,
                payload_hex,
                pts_ms,
            } => {
                if let Ok(payload) = parse_hex_bytes(payload_hex, "payload_hex") {
                    let _ = self.ingest_cea608_packet(*channel, &payload, *pts_ms);
                }
            }
            PersistedJournalEntry::Cea708 {
                service,
                payload_hex,
                pts_ms,
            } => {
                if let Ok(payload) = parse_hex_bytes(payload_hex, "payload_hex") {
                    let _ = self.ingest_cea708_packet(*service, &payload, *pts_ms);
                }
            }
            PersistedJournalEntry::SeiTriplets {
                triplets_hex,
                pts_ms,
            } => {
                if let Ok(bytes) = parse_hex_bytes(triplets_hex, "triplets_hex") {
                    let triplets: Vec<[u8; 3]> =
                        bytes.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect();
                    let _ = self.ingest_sei_triplets(&triplets, *pts_ms);
                }
            }
            PersistedJournalEntry::LiveCue {
                start_ms,
                end_ms,
                text,
            } => {
                self.ingest_live_cue(*start_ms, *end_ms, text.clone());
            }
            PersistedJournalEntry::Counters {
                last_pts_ms,
                frames_processed,
                frames_burned,
                glyphs_burned,
            } => {
                self.last_pts_ms = self.last_pts_ms.max(*last_pts_ms);
                self.frames_processed = self.frames_processed.max(*frames_processed);
                self.frames_burned = self.frames_burned.max(*frames_burned);
                self.glyphs_burned = self.glyphs_burned.max(*glyphs_burned);
            }
        }
    }

    fn apply_journal_record(&mut self, record: &PersistedJournalRecord) {
        if record.session_id != self.session_id || record.revision <= self.revision {
            return;
        }
        self.replaying = true;
        self.apply_journal_entry_inner(&record.entry);
        self.replaying = false;
        self.revision = record.revision;
    }

    fn selected_cea608_index(&self) -> Option<usize> {
        match self.config.cea_channel.as_str() {
            "cc1" => Some(0),
            "cc2" => Some(1),
            "cc3" => Some(2),
            "cc4" => Some(3),
            _ => None,
        }
    }

    /// Feed one live incoming CEA-608 byte payload (`channel` in `1..=4`,
    /// where 1/2 are Field 1 CC1/CC2 and 3/4 are Field 2 CC3/CC4).
    pub fn ingest_cea608_packet(
        &mut self,
        channel: u8,
        payload: &[u8],
        pts_ms: u64,
    ) -> Vec<LoadedCue> {
        if !self.replaying {
            self.revision = self.revision.saturating_add(1);
        }
        self.ingest_cea608_packet_inner(channel, payload, pts_ms)
    }

    fn ingest_cea608_packet_inner(
        &mut self,
        channel: u8,
        payload: &[u8],
        pts_ms: u64,
    ) -> Vec<LoadedCue> {
        self.last_pts_ms = self.last_pts_ms.max(pts_ms);
        self.packets_ingested += 1;
        let idx = usize::from(channel.saturating_sub(1)).min(3);
        let mut pairs = Vec::with_capacity(payload.len() / 2);
        let mut i = 0usize;
        while i + 1 < payload.len() {
            pairs.push((payload[i], payload[i + 1]));
            i += 2;
        }
        let emitted = self.cea608[idx].feed(&pairs, pts_ms);
        let record_channel = self.selected_cea608_index() == Some(idx);
        let mut out = Vec::new();
        for cue in emitted {
            let loaded = LoadedCue {
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                text: cue.rows.join("\n"),
            };
            if record_channel {
                self.completed_cues.push(loaded.clone());
                out.push(loaded);
            }
        }
        out
    }

    /// Feed one live incoming CEA-708 service-block packet payload.
    pub fn ingest_cea708_packet(
        &mut self,
        service: u8,
        payload: &[u8],
        pts_ms: u64,
    ) -> Vec<LoadedCue> {
        if !self.replaying {
            self.revision = self.revision.saturating_add(1);
        }
        self.ingest_cea708_packet_inner(service, payload, pts_ms)
    }

    fn ingest_cea708_packet_inner(
        &mut self,
        service: u8,
        payload: &[u8],
        pts_ms: u64,
    ) -> Vec<LoadedCue> {
        self.last_pts_ms = self.last_pts_ms.max(pts_ms);
        self.packets_ingested += 1;
        let entry = self
            .cea708
            .entry(service)
            .or_insert_with(|| (captions_engine::Cea708::new(), pts_ms));
        entry.1 = entry.1.max(pts_ms);
        let emitted = entry.0.feed(payload, pts_ms, service);
        let record_708 = self.config.cea_channel == "708";
        let mut out = Vec::new();
        for cue in emitted {
            let loaded = LoadedCue {
                start_ms: cue.start_ms,
                end_ms: cue.end_ms,
                text: cue.text,
            };
            if record_708 {
                self.completed_cues.push(loaded.clone());
                out.push(loaded);
            }
        }
        out
    }

    fn flush_dtvcc(&mut self, out: &mut Vec<LoadedCue>) {
        if self.dtvcc_expected == 0 || self.dtvcc_buf.len() < self.dtvcc_expected {
            return;
        }
        self.dtvcc_buf.truncate(self.dtvcc_expected);
        let buf = std::mem::take(&mut self.dtvcc_buf);
        self.dtvcc_expected = 0;
        let pts_ms = self.dtvcc_pts_ms;
        let mut pos = 0usize;
        while pos < buf.len() {
            let start = pos;
            let header = buf[pos];
            pos += 1;
            let mut service = (header >> 5) & 0x07;
            let block_len = usize::from(header & 0x1F);
            if service == 0 {
                break;
            }
            if service == 7 {
                let Some(&ext) = buf.get(pos) else {
                    break;
                };
                service = ext & 0x3F;
                pos += 1;
                if service < 7 {
                    break;
                }
            }
            let Some(end) = pos.checked_add(block_len).filter(|&end| end <= buf.len()) else {
                break;
            };
            if block_len > 0 {
                out.extend(self.ingest_cea708_packet_inner(service, &buf[start..end], pts_ms));
            }
            pos = end;
        }
    }

    /// Feed live ATSC A/53 GA94 / CTA-708 `cc_data()` 3-byte triplets extracted
    /// from incoming H.264/HEVC/MPEG-2 capture packets.
    pub fn ingest_sei_triplets(&mut self, triplets: &[[u8; 3]], pts_ms: u64) -> Vec<LoadedCue> {
        if !self.replaying && !triplets.is_empty() {
            self.revision = self.revision.saturating_add(1);
        }
        let mut f1 = Vec::new();
        let mut f2 = Vec::new();
        let mut out = Vec::new();
        for &[hdr, d1, d2] in triplets {
            if (hdr & 0x04) == 0 {
                continue;
            }
            match hdr & 0x03 {
                0 => {
                    f1.push(d1);
                    f1.push(d2);
                }
                1 => {
                    f2.push(d1);
                    f2.push(d2);
                }
                3 => {
                    let size_code = usize::from(d1 & 0x3F);
                    self.dtvcc_expected = if size_code == 0 {
                        127
                    } else {
                        size_code * 2 - 1
                    };
                    self.dtvcc_buf.clear();
                    self.dtvcc_buf.push(d2);
                    self.dtvcc_pts_ms = pts_ms;
                    if self.dtvcc_buf.len() >= self.dtvcc_expected {
                        self.flush_dtvcc(&mut out);
                    }
                }
                2 => {
                    if self.dtvcc_expected > 0 && self.dtvcc_buf.len() < self.dtvcc_expected {
                        self.dtvcc_buf.push(d1);
                        if self.dtvcc_buf.len() < self.dtvcc_expected {
                            self.dtvcc_buf.push(d2);
                        }
                        if self.dtvcc_buf.len() >= self.dtvcc_expected {
                            self.flush_dtvcc(&mut out);
                        }
                    }
                }
                _ => {}
            }
        }
        if !f1.is_empty() {
            out.extend(self.ingest_cea608_packet_inner(1, &f1, pts_ms));
            out.extend(self.ingest_cea608_packet_inner(2, &f1, pts_ms));
        }
        if !f2.is_empty() {
            out.extend(self.ingest_cea608_packet_inner(3, &f2, pts_ms));
            out.extend(self.ingest_cea608_packet_inner(4, &f2, pts_ms));
        }
        out
    }

    /// Feed an explicit timed live caption cue.
    pub fn ingest_live_cue(&mut self, start_ms: u64, end_ms: u64, text: String) {
        let end = end_ms.max(start_ms.saturating_add(1));
        if !self.replaying {
            self.revision = self.revision.saturating_add(1);
        }
        self.last_pts_ms = self.last_pts_ms.max(end.max(start_ms));
        self.packets_ingested += 1;
        self.completed_cues.push(LoadedCue {
            start_ms,
            end_ms: end,
            text,
        });
    }

    /// All captions currently on screen at `pts_ms` — combining preloaded cues,
    /// completed live cues, and live in-flight CEA-608/708 screen state so
    /// captions appear on the very first live frame after arrival.
    pub fn visible_at(&self, pts_ms: u64) -> Vec<LoadedCue> {
        let mut visible: Vec<LoadedCue> = self
            .preloaded_cues
            .iter()
            .chain(self.completed_cues.iter())
            .filter(|cue| cue.start_ms <= pts_ms && pts_ms < cue.end_ms)
            .cloned()
            .collect();
        if let Some(idx) = self.selected_cea608_index() {
            if let Some(live) = self.cea608[idx].current_visible(pts_ms) {
                if live.start_ms <= pts_ms {
                    let text = live.rows.join("\n");
                    if !visible
                        .iter()
                        .any(|c| c.text == text && c.start_ms == live.start_ms)
                    {
                        visible.push(LoadedCue {
                            start_ms: live.start_ms,
                            end_ms: live.end_ms,
                            text,
                        });
                    }
                }
            }
        } else if self.config.cea_channel == "708" {
            for (&service, (decoder, _)) in &self.cea708 {
                if let Some(live) = decoder.current_visible(pts_ms, service) {
                    if live.start_ms <= pts_ms
                        && !visible
                            .iter()
                            .any(|c| c.text == live.text && c.start_ms == live.start_ms)
                    {
                        visible.push(LoadedCue {
                            start_ms: live.start_ms,
                            end_ms: live.end_ms,
                            text: live.text,
                        });
                    }
                }
            }
        }
        visible.sort_by(|left, right| {
            left.start_ms
                .cmp(&right.start_ms)
                .then(left.end_ms.cmp(&right.end_ms))
        });
        visible
    }

    /// Burn active live captions directly onto a live BGRA frame buffer.
    pub fn burn_into_bgra(
        &mut self,
        width: u32,
        height: u32,
        bgra: &mut [u8],
        pts_ms: u64,
    ) -> R<RenderReport> {
        self.burn_into_bgra_counted(width, height, bgra, pts_ms, true)
    }

    fn burn_into_bgra_counted(
        &mut self,
        width: u32,
        height: u32,
        bgra: &mut [u8],
        pts_ms: u64,
        count_frame: bool,
    ) -> R<RenderReport> {
        let should_count = count_frame && self.last_counted_pts_ms != Some(pts_ms);
        if should_count {
            self.last_pts_ms = self.last_pts_ms.max(pts_ms);
            self.frames_processed += 1;
            self.last_counted_pts_ms = Some(pts_ms);
        }
        if !self.config.burn_in {
            return Ok(RenderReport::default());
        }
        let visible = self.visible_at(pts_ms);
        if visible.is_empty() {
            return Ok(RenderReport::default());
        }
        let mut canvas = Canvas::from_bgra(width, height, bgra)?;
        let _lease = reserve_budget(
            canvas.rgb.len() as u64 * 4,
            "live caption burn-in frame",
            self.config.yolo,
        )?;
        let refs: Vec<&LoadedCue> = visible.iter().collect();
        let report = render_cues(&mut canvas, &self.config.style, &refs)?;
        canvas.write_bgra(bgra)?;
        if should_count && (report.glyphs > 0 || !report.blocks.is_empty()) {
            self.frames_burned += 1;
            self.glyphs_burned += report.glyphs as u64;
        }
        Ok(report)
    }

    /// True when the session would burn visible caption pixels at `pts_ms`.
    fn has_visible_burn_at(&self, pts_ms: u64) -> bool {
        self.config.burn_in && !self.visible_at(pts_ms).is_empty()
    }

    /// Record that a video packet passed through the sink without needing any
    /// pixel burn-in at `pts_ms`.
    fn record_unburned_packet(&mut self, pts_ms: u64) {
        if self.last_counted_pts_ms != Some(pts_ms) {
            self.last_pts_ms = self.last_pts_ms.max(pts_ms);
            self.frames_processed += 1;
            self.last_counted_pts_ms = Some(pts_ms);
        }
    }

    /// Burn active live captions directly into an incoming live capture `Packet`.
    pub fn burn_into_capture_packet(
        &mut self,
        packet: &mut CapturePacket,
        width: u32,
        height: u32,
    ) -> R<RenderReport> {
        match packet.kind {
            CapturePacketKind::KeyFrame | CapturePacketKind::DeltaFrame => {
                let expected = (width as usize) * (height as usize) * 4;
                if packet.bytes.len() != expected {
                    return Ok(RenderReport::default());
                }
                self.burn_into_bgra(width, height, &mut packet.bytes, packet.pts_ms)
            }
            CapturePacketKind::Config | CapturePacketKind::Audio => Ok(RenderReport::default()),
        }
    }

    /// Snapshot all cues (completed + currently visible live captions) as a
    /// sorted `LoadedTrack` without mutating decoder state.
    pub fn snapshot_track(&self, at_ms: u64) -> LoadedTrack {
        let mut cues = self.preloaded_cues.clone();
        cues.extend(self.completed_cues.iter().cloned());
        let end_ts = at_ms.max(self.last_pts_ms).saturating_add(1);
        if let Some(idx) = self.selected_cea608_index() {
            if let Some(live) = self.cea608[idx].current_visible(end_ts) {
                let text = live.rows.join("\n");
                if !cues
                    .iter()
                    .any(|c| c.start_ms == live.start_ms && c.text == text)
                {
                    cues.push(LoadedCue {
                        start_ms: live.start_ms,
                        end_ms: live.end_ms,
                        text,
                    });
                }
            }
        } else if self.config.cea_channel == "708" {
            for (&service, (decoder, last)) in &self.cea708 {
                if let Some(live) = decoder.current_visible(end_ts.max(*last + 1), service) {
                    if !cues
                        .iter()
                        .any(|c| c.start_ms == live.start_ms && c.text == live.text)
                    {
                        cues.push(LoadedCue {
                            start_ms: live.start_ms,
                            end_ms: live.end_ms,
                            text: live.text,
                        });
                    }
                }
            }
        }
        cues.sort_by(|left, right| {
            left.start_ms
                .cmp(&right.start_ms)
                .then(left.end_ms.cmp(&right.end_ms))
        });
        LoadedTrack {
            kind: self.source_kind,
            cues,
        }
    }

    /// Flush all stateful CEA-608/708 decoders at `at_ms` and return the
    /// complete `LoadedTrack`.
    pub fn flush(&mut self, at_ms: u64) -> LoadedTrack {
        let end_ts = at_ms.max(self.last_pts_ms).saturating_add(1);
        if let Some(idx) = self.selected_cea608_index() {
            for cue in self.cea608[idx].flush(end_ts) {
                let text = cue.rows.join("\n");
                if !self
                    .completed_cues
                    .iter()
                    .any(|c| c.start_ms == cue.start_ms && c.text == text)
                {
                    self.completed_cues.push(LoadedCue {
                        start_ms: cue.start_ms,
                        end_ms: cue.end_ms,
                        text,
                    });
                }
            }
        } else if self.config.cea_channel == "708" {
            let mut flushed = Vec::new();
            for (&service, (decoder, last)) in &mut self.cea708 {
                for cue in decoder.flush(end_ts.max(*last + 1), service) {
                    flushed.push(LoadedCue {
                        start_ms: cue.start_ms,
                        end_ms: cue.end_ms,
                        text: cue.text,
                    });
                }
            }
            for cue in flushed {
                if !self
                    .completed_cues
                    .iter()
                    .any(|c| c.start_ms == cue.start_ms && c.text == cue.text)
                {
                    self.completed_cues.push(cue);
                }
            }
        }
        self.snapshot_track(end_ts)
    }

    /// Report current live session status with explicit runtime provenance.
    pub fn status_json_with_runtime(
        &self,
        timestamp_ms: Option<u64>,
        runtime: LiveRuntimeMode,
        state_file: Option<&Path>,
    ) -> Value {
        let ts = timestamp_ms.unwrap_or(self.last_pts_ms);
        let visible = self.visible_at(ts);
        let track = self.snapshot_track(ts);
        let persisted_path = state_file.or(self.persisted_path.as_deref());
        json!({
            "active": true,
            "persisted": self.persisted || persisted_path.is_some(),
            "runtime": runtime.word(),
            "capture_attached": runtime.capture_attached(),
            "state_file": persisted_path.map(|p| p.display().to_string()),
            "cea_channel": self.config.cea_channel,
            "source_kind": self.source_kind.word(),
            "source": self.source_path.as_ref().map(|p| p.display().to_string()),
            "burn_in": self.config.burn_in,
            "embed_subtitle": self.config.embed_subtitle,
            "sidecars": self.config.sidecars,
            "sidecar_dir": self.config.sidecar_dir.as_ref().map(|p| p.display().to_string()),
            "output": self.config.output.as_ref().map(|p| p.display().to_string()),
            "embedded_output": self.config.embedded_output.as_ref().map(|p| p.display().to_string()),
            "packets_ingested": self.packets_ingested,
            "frames_processed": self.frames_processed,
            "frames_burned": self.frames_burned,
            "glyphs_burned": self.glyphs_burned,
            "last_pts_ms": self.last_pts_ms,
            "cue_count": track.cues.len(),
            "visible": visible.iter().map(cue_json).collect::<Vec<_>>(),
            "style": self.config.style.to_json(),
            "budget": if budget_unbounded(self.config.yolo) { "unbounded" } else { "charged" },
        })
    }
}

/// A `PacketSink` adapter that burns live captions into incoming BGRA capture
/// packets before forwarding them to any downstream recording, streaming, or
/// test sink, and flushes companion sidecars and embedded MP4 subtitle tracks
/// on `finish()`.
pub struct CaptionBurnInPacketSink {
    inner: Box<dyn PacketSink>,
    recorded_path: Option<PathBuf>,
    width: u32,
    height: u32,
    last_disk_poll: Option<Instant>,
}

impl CaptionBurnInPacketSink {
    /// Wrap a production recording, streaming, or replay sink so every live
    /// video packet dynamically burns captions from the active (or persisted)
    /// live caption session, and `finish()` flushes sidecars and embedded MP4
    /// timed-text subtitles onto `recorded_path` when supplied.
    pub fn live(
        inner: Box<dyn PacketSink>,
        width: u32,
        height: u32,
        recorded_path: Option<PathBuf>,
    ) -> Self {
        let _ = hydrate_live_session_from_disk();
        Self {
            inner,
            recorded_path,
            width,
            height,
            last_disk_poll: Some(Instant::now()),
        }
    }

    fn resolve_session(&mut self) -> Option<Arc<Mutex<LiveCaptionSession>>> {
        let should_poll = self
            .last_disk_poll
            .is_none_or(|prev| prev.elapsed() >= Duration::from_millis(250));
        if should_poll {
            self.last_disk_poll = Some(Instant::now());
            let _ = hydrate_live_session_from_disk();
        }
        active_live_session()
    }
}

impl PacketSink for CaptionBurnInPacketSink {
    fn write_packet(&mut self, packet: &CapturePacket) -> R<()> {
        match packet.kind {
            CapturePacketKind::KeyFrame | CapturePacketKind::DeltaFrame => {
                let expected = (self.width as usize) * (self.height as usize) * 4;
                if packet.bytes.len() != expected {
                    return self.inner.write_packet(packet);
                }
                if let Some(session) = self.resolve_session() {
                    let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
                    if guard.has_visible_burn_at(packet.pts_ms) {
                        let mut burned = packet.clone();
                        guard.burn_into_capture_packet(&mut burned, self.width, self.height)?;
                        drop(guard);
                        return self.inner.write_packet(&burned);
                    }
                    guard.record_unburned_packet(packet.pts_ms);
                }
                self.inner.write_packet(packet)
            }
            CapturePacketKind::Config | CapturePacketKind::Audio => self.inner.write_packet(packet),
        }
    }

    fn write_bundle(&mut self, packet: &CapturePacket, stems: &[&[f32]]) -> R<()> {
        match packet.kind {
            CapturePacketKind::Audio => self.inner.write_bundle(packet, stems),
            _ => self.write_packet(packet),
        }
    }

    fn finish(&mut self) -> R<()> {
        self.inner.finish()?;
        let Some(session) = active_or_persisted_live_session() else {
            return Ok(());
        };
        sync_persisted_counters_if_active(&session);
        if let Some(ref recorded_path) = self.recorded_path {
            return finalize_live_recording_for_session(&session, recorded_path);
        }
        let (track, config, source_path) = {
            let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
            let last_pts = guard.last_pts_ms;
            let track = guard.flush(last_pts);
            (track, guard.config.clone(), guard.source_path.clone())
        };
        if !track.cues.is_empty() && !config.sidecars.is_empty() {
            if let Some(anchor) = config
                .output
                .as_deref()
                .or(config.embedded_output.as_deref())
            {
                let sidecar_paths =
                    resolve_sidecar_paths(anchor, config.sidecar_dir.as_deref(), &config.sidecars)?;
                for (fmt, path) in sidecar_paths {
                    write_sidecar(
                        &track,
                        source_path.as_deref().unwrap_or(Path::new("")),
                        &path,
                        &fmt,
                        config.strip_metadata,
                        config.overwrite,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn request_keyframe(&mut self) {
        self.inner.request_keyframe();
    }

    fn set_paused_offset_ms(&mut self, offset_ms: u64) {
        self.inner.set_paused_offset_ms(offset_ms);
    }

    fn discard_dropped_packet(&mut self, kind: CapturePacketKind) {
        self.inner.discard_dropped_packet(kind);
    }
}

static ACTIVE_LIVE_SESSION: OnceLock<Mutex<Option<Arc<Mutex<LiveCaptionSession>>>>> =
    OnceLock::new();

fn live_session_slot() -> &'static Mutex<Option<Arc<Mutex<LiveCaptionSession>>>> {
    ACTIVE_LIVE_SESSION.get_or_init(|| Mutex::new(None))
}

/// Register (or replace) the active live caption burn-in session used by
/// `StudioSession`, `CaptionBurnInPacketSink`, `NetworkStreamFrameSource`,
/// and `recorder`.
pub fn set_active_live_session(session: Option<Arc<Mutex<LiveCaptionSession>>>) {
    let mut slot = live_session_slot()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    *slot = session;
}

/// Clone the currently registered live caption burn-in session, if any.
pub fn active_live_session() -> Option<Arc<Mutex<LiveCaptionSession>>> {
    live_session_slot()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .clone()
}

/// Synchronize the in-process active session with durable disk state while the
/// caller ALREADY holds `LiveSessionStoreLock` (Level 1).
///
/// Strictly obeys the lock hierarchy (`store_lock` -> `session_mutex` ->
/// `slot_lock`) and performs O(new journal bytes) incremental tail-reads when
/// the checkpoint matches instead of reloading or replaying prior history.
fn sync_live_session_locked(
    store: &LiveSessionStoreLock,
) -> R<Option<(Arc<Mutex<LiveCaptionSession>>, Option<PathBuf>)>> {
    let state_path = live_session_state_path();
    if let Some(existing) = active_live_session() {
        let (
            persisted,
            prev_path,
            prev_session_id,
            prev_checkpoint_seq,
            prev_journal_offset,
            prev_rev,
            yolo,
            fp,
            fb,
            gb,
            lpts,
            last_counted,
        ) = {
            let guard = existing.lock().unwrap_or_else(|e| e.into_inner());
            (
                guard.persisted,
                guard.persisted_path.clone(),
                guard.session_id,
                guard.checkpoint_seq,
                guard.journal_offset,
                guard.revision,
                guard.config.yolo,
                guard.frames_processed,
                guard.frames_burned,
                guard.glyphs_burned,
                guard.last_pts_ms,
                guard.last_counted_pts_ms,
            )
        };
        if !persisted {
            return Ok(Some((existing, None)));
        }
        if prev_path.as_deref() == Some(state_path.as_path()) {
            if !state_path.exists() {
                set_active_live_session(None);
                return Ok(None);
            }
            if let Some(meta) = read_session_meta_locked(store)? {
                if meta.session_id == prev_session_id && meta.checkpoint_seq == prev_checkpoint_seq
                {
                    let journal_len = journal_file_len_locked(store)?;
                    if journal_len == prev_journal_offset {
                        // Fast path: O(1), zero checkpoint reads, zero journal reads.
                        return Ok(Some((existing, Some(state_path))));
                    }
                    if journal_len > prev_journal_offset {
                        // Incremental path: read and apply ONLY newly appended bytes.
                        let (records, new_offset) =
                            read_journal_tail_locked(store, prev_journal_offset, yolo)?;
                        if !records.is_empty() || new_offset != prev_journal_offset {
                            let mut guard = existing.lock().unwrap_or_else(|e| e.into_inner());
                            for record in &records {
                                guard.apply_journal_record(record);
                            }
                            guard.journal_offset = new_offset;
                            #[cfg(test)]
                            if !records.is_empty() {
                                guard.test_journal_tail_reads =
                                    guard.test_journal_tail_reads.saturating_add(1);
                            }
                        }
                        return Ok(Some((existing, Some(state_path))));
                    }
                }
            }
            // Checkpoint changed (external compaction or new session) or meta absent:
            // reload checkpoint once and apply only its uncompacted journal tail.
            if let Some((mut disk, path)) = load_persisted_live_session_locked(store)? {
                if disk.session_id == prev_session_id {
                    if disk.revision <= prev_rev {
                        {
                            let mut guard = existing.lock().unwrap_or_else(|e| e.into_inner());
                            guard.checkpoint_seq = disk.checkpoint_seq;
                            guard.checkpoint_bytes = disk.checkpoint_bytes;
                            guard.journal_offset = disk.journal_offset;
                        }
                        return Ok(Some((existing, Some(path))));
                    }
                    disk.frames_processed = disk.frames_processed.max(fp);
                    disk.frames_burned = disk.frames_burned.max(fb);
                    disk.glyphs_burned = disk.glyphs_burned.max(gb);
                    disk.last_pts_ms = disk.last_pts_ms.max(lpts);
                    disk.last_counted_pts_ms = match (disk.last_counted_pts_ms, last_counted) {
                        (Some(a), Some(b)) => Some(a.max(b)),
                        (Some(a), None) | (None, Some(a)) => Some(a),
                        (None, None) => None,
                    };
                }
                let arc = Arc::new(Mutex::new(disk));
                set_active_live_session(Some(arc.clone()));
                return Ok(Some((arc, Some(path))));
            }
            set_active_live_session(None);
            return Ok(None);
        }
    }
    if let Some((loaded, path)) = load_persisted_live_session_locked(store)? {
        let arc = Arc::new(Mutex::new(loaded));
        set_active_live_session(Some(arc.clone()));
        return Ok(Some((arc, Some(path))));
    }
    Ok(None)
}

/// Compact the append-only journal into a fresh checkpoint when geometric
/// compaction is due, holding `LiveSessionStoreLock` (Level 1) and never
/// holding the session mutex across disk I/O.
fn maybe_compact_session_locked(
    store: &LiveSessionStoreLock,
    session: &Arc<Mutex<LiveCaptionSession>>,
    defer_on_error: bool,
) -> R<()> {
    let state_path = live_session_state_path();
    let (snapshot, yolo) = {
        let guard = session.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.persisted
            || guard.persisted_path.as_deref() != Some(state_path.as_path())
            || !guard.should_compact()
        {
            return Ok(());
        }
        let next_seq = guard.checkpoint_seq.saturating_add(1);
        (guard.build_checkpoint_snapshot(next_seq), guard.config.yolo)
    };
    match write_checkpoint_snapshot_locked(store, &snapshot, yolo) {
        Ok((_, written)) => {
            let mut guard = session.lock().unwrap_or_else(|e| e.into_inner());
            if guard.session_id == snapshot.session_id {
                guard.checkpoint_seq = snapshot.checkpoint_seq;
                guard.checkpoint_bytes = written;
                guard.journal_offset = 0;
                #[cfg(test)]
                {
                    guard.test_checkpoint_writes = guard.test_checkpoint_writes.saturating_add(1);
                    guard.test_bytes_written = guard.test_bytes_written.saturating_add(written);
                }
            }
            Ok(())
        }
        Err(_) if defer_on_error => Ok(()),
        Err(error) => Err(error),
    }
}

/// Hydrate or refresh the in-process live caption session from the durable
/// persisted session store (`DISC_LIBRARY_DATA/live_caption_session.json` +
/// incremental `.journal`) when one exists and has new records. Never
/// overwrites a non-persisted explicit in-memory session installed directly by
/// library callers or unit tests, and strictly obeys the lock hierarchy
/// (`store_lock` -> `session_mutex` -> `slot_lock`).
pub fn hydrate_live_session_from_disk() -> R<Option<Arc<Mutex<LiveCaptionSession>>>> {
    let current = active_live_session();
    if let Some(ref arc) = current {
        let persisted = {
            let guard = arc.lock().unwrap_or_else(|e| e.into_inner());
            guard.persisted
        };
        if !persisted {
            return Ok(current);
        }
    } else if !live_session_state_path().exists() {
        return Ok(None);
    }
    let store = lock_live_session_store()?;
    Ok(sync_live_session_locked(&store)?.map(|(session, _)| session))
}

/// Resolve the active live caption session, hydrating from disk if needed.
pub fn active_or_persisted_live_session() -> Option<Arc<Mutex<LiveCaptionSession>>> {
    if let Ok(Some(session)) = hydrate_live_session_from_disk() {
        return Some(session);
    }
    active_live_session()
}

/// Persist capture frame/burn counters incrementally using the strict lock
/// order (`store_lock` -> `session_mutex`) and an O(1) journal append.
fn sync_persisted_counters_if_active(session: &Arc<Mutex<LiveCaptionSession>>) {
    let state_path = live_session_state_path();
    let counters = {
        let guard = session.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.persisted || guard.persisted_path.as_deref() != Some(state_path.as_path()) {
            return;
        }
        (
            guard.session_id,
            guard.last_pts_ms,
            guard.frames_processed,
            guard.frames_burned,
            guard.glyphs_burned,
        )
    };
    if !state_path.exists() {
        return;
    }
    let Ok(store) = lock_live_session_store() else {
        return;
    };
    let Ok(Some((active, active_path))) = sync_live_session_locked(&store) else {
        return;
    };
    if active_path.as_deref() != Some(state_path.as_path()) {
        return;
    }
    let (record, yolo) = {
        let mut guard = active.lock().unwrap_or_else(|e| e.into_inner());
        if !guard.persisted || guard.session_id != counters.0 {
            return;
        }
        guard.last_pts_ms = guard.last_pts_ms.max(counters.1);
        guard.frames_processed = guard.frames_processed.max(counters.2);
        guard.frames_burned = guard.frames_burned.max(counters.3);
        guard.glyphs_burned = guard.glyphs_burned.max(counters.4);
        guard.revision = guard.revision.saturating_add(1);
        let record = PersistedJournalRecord {
            session_id: guard.session_id,
            revision: guard.revision,
            entry: PersistedJournalEntry::Counters {
                last_pts_ms: guard.last_pts_ms,
                frames_processed: guard.frames_processed,
                frames_burned: guard.frames_burned,
                glyphs_burned: guard.glyphs_burned,
            },
        };
        (record, guard.config.yolo)
    };
    if let Ok(written) = append_journal_records_locked(&store, &[record], yolo) {
        {
            let mut guard = active.lock().unwrap_or_else(|e| e.into_inner());
            guard.journal_offset = guard.journal_offset.saturating_add(written);
            #[cfg(test)]
            {
                guard.test_journal_appends = guard.test_journal_appends.saturating_add(1);
                guard.test_bytes_written = guard.test_bytes_written.saturating_add(written);
            }
        }
        let _ = maybe_compact_session_locked(&store, &active, true);
    }
}

/// Burn captions from the active live session directly into a live `StudioSession`
/// composited frame.
#[allow(dead_code)]
pub fn burn_active_live_frame(frame: &mut CaptureFrame, pts_ms: u64) -> R<()> {
    let Some(session) = active_or_persisted_live_session() else {
        return Ok(());
    };
    let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
    let _ = guard.burn_into_bgra(frame.width, frame.height, &mut frame.bgra, pts_ms)?;
    Ok(())
}

/// Burn captions from the active live session onto a preview / virtual-camera
/// canvas returned by `StudioSession::step_with_audio_pts` without mutating
/// the packet-sink burn counters owned by `CaptionBurnInPacketSink`.
pub fn burn_active_live_preview_frame(frame: &mut CaptureFrame, pts_ms: u64) -> R<()> {
    let Some(session) = active_live_session() else {
        return Ok(());
    };
    let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
    let _ =
        guard.burn_into_bgra_counted(frame.width, frame.height, &mut frame.bgra, pts_ms, false)?;
    Ok(())
}

/// Feed live ATSC A/53 / CTA-708 SEI caption triplets extracted from incoming
/// capture stream packets into the active live caption session.
///
/// Strictly obeys the lock hierarchy (`store_lock` -> `session_mutex` ->
/// `slot_lock`), never holds the session mutex during disk I/O, and appends
/// incrementally to the journal in O(new triplets) time with geometric
/// compaction instead of replaying or rewriting historical session state.
pub fn ingest_active_live_sei_triplets(triplets: &[[u8; 3]], pts_ms: u64) {
    if triplets.is_empty() {
        return;
    }
    // Fast path for non-persisted in-memory sessions or when no session exists.
    if let Some(current) = active_live_session() {
        let mut guard = current.lock().unwrap_or_else(|error| error.into_inner());
        if !guard.persisted {
            let _ = guard.ingest_sei_triplets(triplets, pts_ms);
            return;
        }
        // Drop the session mutex BEFORE acquiring the store lock (Level 1).
    } else if !live_session_state_path().exists() {
        return;
    }

    let Ok(store) = lock_live_session_store() else {
        return;
    };
    let Ok(Some((session, state_path))) = sync_live_session_locked(&store) else {
        return;
    };

    let mut flat = Vec::with_capacity(triplets.len() * 3);
    for t in triplets {
        flat.extend_from_slice(t);
    }
    let triplets_hex = encode_hex_bytes(&flat);

    let persist_work = {
        let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
        let _ = guard.ingest_sei_triplets(triplets, pts_ms);
        if guard.persisted
            && state_path.is_some()
            && guard.persisted_path.as_deref() == Some(live_session_state_path().as_path())
        {
            Some((
                PersistedJournalRecord {
                    session_id: guard.session_id,
                    revision: guard.revision,
                    entry: PersistedJournalEntry::SeiTriplets {
                        triplets_hex,
                        pts_ms,
                    },
                },
                guard.config.yolo,
            ))
        } else {
            None
        }
    };

    if let Some((record, yolo)) = persist_work {
        if let Ok(written) = append_journal_records_locked(&store, &[record], yolo) {
            {
                let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
                guard.journal_offset = guard.journal_offset.saturating_add(written);
                #[cfg(test)]
                {
                    guard.test_journal_appends = guard.test_journal_appends.saturating_add(1);
                    guard.test_bytes_written = guard.test_bytes_written.saturating_add(written);
                }
            }
            let _ = maybe_compact_session_locked(&store, &session, true);
        }
    }
}

/// Flush a live caption session when a live recording completes, writing
/// requested companion sidecars and, when configured, embedding the decoded
/// timed-text subtitle track into the finished MP4 recording via safe staged
/// publication.
fn finalize_live_recording_for_session(
    session: &Arc<Mutex<LiveCaptionSession>>,
    recorded_path: &Path,
) -> R<()> {
    let (track, config, source_path) = {
        let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
        let last_pts = guard.last_pts_ms;
        let track = guard.flush(last_pts);
        (track, guard.config.clone(), guard.source_path.clone())
    };
    if track.cues.is_empty() {
        return Ok(());
    }
    if !config.sidecars.is_empty() {
        let sidecar_paths = resolve_sidecar_paths(
            recorded_path,
            config.sidecar_dir.as_deref(),
            &config.sidecars,
        )?;
        for (fmt, path) in sidecar_paths {
            write_sidecar(
                &track,
                source_path.as_deref().unwrap_or(Path::new("")),
                &path,
                &fmt,
                config.strip_metadata,
                config.overwrite,
            )?;
        }
    }
    if config.embed_subtitle {
        let ext = recorded_path
            .extension()
            .and_then(|v| v.to_str())
            .map(|v| v.to_ascii_lowercase())
            .unwrap_or_default();
        if ext == "mp4" && recorded_path.is_file() {
            let target = config
                .embedded_output
                .clone()
                .unwrap_or_else(|| recorded_path.to_path_buf());
            let staged = unique_staged_path(&target, "live-mp4")?;
            let mux = inject_mp4(
                &track,
                Some(recorded_path),
                &staged,
                &config.style,
                config.yolo,
            );
            match mux {
                Ok(_) => {
                    let allow_overwrite = config.overwrite || same_path(&target, recorded_path);
                    publish_staged_file(&staged, &target, "live caption mp4", allow_overwrite)?;
                }
                Err(error) => {
                    let _ = std::fs::remove_file(&staged);
                    return Err(error);
                }
            }
        }
    }
    Ok(())
}

/// Flush the active live caption session when a live recording completes.
#[allow(dead_code)]
pub fn finalize_active_live_recording(recorded_path: &Path) -> R<()> {
    let Some(session) = active_or_persisted_live_session() else {
        return Ok(());
    };
    finalize_live_recording_for_session(&session, recorded_path)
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

/// Normalize a path to a canonicalized absolute form, resolving symlinks on the
/// deepest existing ancestor and collapsing `.` components even when the final
/// path does not yet exist on disk.
fn normalize_path(path: &Path) -> PathBuf {
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir()
            .map(|cwd| cwd.join(path))
            .unwrap_or_else(|_| path.to_path_buf())
    };
    if let Ok(canon) = std::fs::canonicalize(&absolute) {
        return canon;
    }
    let mut cleaned = PathBuf::new();
    for component in absolute.components() {
        match component {
            Component::CurDir => {}
            other => cleaned.push(other.as_os_str()),
        }
    }
    let mut tail: Vec<std::ffi::OsString> = Vec::new();
    let mut cursor = cleaned.as_path();
    while !cursor.exists() {
        if let Some(name) = cursor.file_name() {
            tail.push(name.to_os_string());
        } else {
            break;
        }
        match cursor.parent() {
            Some(parent) if !parent.as_os_str().is_empty() && parent != cursor => cursor = parent,
            _ => break,
        }
    }
    let mut resolved = std::fs::canonicalize(cursor).unwrap_or_else(|_| cursor.to_path_buf());
    for part in tail.into_iter().rev() {
        resolved.push(part);
    }
    resolved
}

/// True when two paths name the same underlying file, including equivalent
/// relative/absolute forms, symlinked parent directories, symlinks to the same
/// target, and Unix hard links sharing the same `(dev, ino)`.
fn same_path(left: &Path, right: &Path) -> bool {
    if disc_os_ffi::fs::same_file_identity(left, right) {
        return true;
    }
    normalize_path(left) == normalize_path(right)
}

/// Refuse any collision between inputs and planned outputs or between two
/// planned outputs before any file is written or replaced.
fn check_path_collisions(inputs: &[(&str, PathBuf)], outputs: &[(String, PathBuf)]) -> R<()> {
    for (in_key, in_path) in inputs {
        for (out_key, out_path) in outputs {
            if same_path(in_path, out_path) {
                return Err(format!("The {in_key} and the {out_key} are the same file"));
            }
        }
    }
    for i in 0..outputs.len() {
        for j in (i + 1)..outputs.len() {
            if same_path(&outputs[i].1, &outputs[j].1) {
                return Err(format!(
                    "The {} and the {} are the same file",
                    outputs[i].0, outputs[j].0
                ));
            }
        }
    }
    Ok(())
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

/// Create parent directories if needed and return a unique sibling staging path.
fn unique_staged_path(target: &Path, label: &str) -> R<PathBuf> {
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    let mut nonce = [0u8; 16];
    getrandom::fill(&mut nonce).map_err(|error| format!("Cannot stage {label}: {error}"))?;
    Ok(target.with_file_name(format!(
        ".caption-burn-in-{label}-{:032x}.part",
        u128::from_ne_bytes(nonce)
    )))
}

/// Atomically publish a completed staged sibling file to `target` without ever
/// pre-deleting an existing destination before the new output is finished.
fn publish_staged_file(staged: &Path, target: &Path, key: &str, overwrite: bool) -> R<u64> {
    if let Err(error) = refuse_existing(target, key, overwrite) {
        let _ = std::fs::remove_file(staged);
        return Err(error);
    }
    if overwrite {
        if let Err(error) = std::fs::rename(staged, target) {
            let _ = std::fs::remove_file(staged);
            return Err(format!(
                "Cannot publish {key} at {}: {error}",
                target.display()
            ));
        }
    } else {
        std::fs::hard_link(staged, target).map_err(|error| {
            let _ = std::fs::remove_file(staged);
            format!("Cannot publish {key} at {}: {error}", target.display())
        })?;
        let _ = std::fs::remove_file(staged);
    }
    std::fs::metadata(target)
        .map(|meta| meta.len())
        .map_err(|error| format!("Cannot verify {key} at {}: {error}", target.display()))
}

/// Write bytes through a staged file, publish it atomically, and prove the result.
fn staged_write(path: &Path, bytes: &[u8], key: &str, overwrite: bool) -> R<u64> {
    let temporary = unique_staged_path(path, "file")?;
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&temporary)
        .map_err(|error| format!("Cannot stage {key} at {}: {error}", path.display()))?;
    let write_res = (|| -> R<()> {
        file.write_all(bytes)
            .map_err(|error| format!("Cannot write {key} at {}: {error}", path.display()))?;
        file.sync_all()
            .map_err(|error| format!("Cannot sync {key} at {}: {error}", path.display()))?;
        Ok(())
    })();
    drop(file);
    if let Err(error) = write_res {
        let _ = std::fs::remove_file(&temporary);
        return Err(error);
    }
    let written = publish_staged_file(&temporary, path, key, overwrite)?;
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
    codec: Option<&'static str>,
    source_bit_depth: Option<u8>,
    bit_depth: Option<u8>,
    rate_control: Option<&'static str>,
    bitrate_kbps: Option<u32>,
    quality: Option<u8>,
    gop: Option<u32>,
    workers: Option<usize>,
    execution_device: Option<String>,
    execution_engine: Option<String>,
}

/// Copy supported audio tracks (`mp4a`, `ac-3`) sample for sample into `writer`.
fn copy_audio_tracks_to_mp4(
    tracks: &[crate::media_pipeline::mp4::Mp4Track],
    video_path: &Path,
    writer: &mut crate::media_pipeline::mp4::Mp4Writer,
    yolo: bool,
    report: &mut InjectReport,
) -> R<()> {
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
                let mut file = std::fs::File::open(video_path)
                    .map_err(|error| format!("Cannot read video: {error}"))?;
                for sample in 0..audio_track.sizes.len() {
                    let bytes =
                        crate::media_pipeline::mp4::read_sample(&mut file, audio_track, sample)?;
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
                let mut file = std::fs::File::open(video_path)
                    .map_err(|error| format!("Cannot read video: {error}"))?;
                for sample in 0..audio_track.sizes.len() {
                    let bytes =
                        crate::media_pipeline::mp4::read_sample(&mut file, audio_track, sample)?;
                    let _lease =
                        reserve_budget(bytes.len() as u64 * 2, "caption mux sample", yolo)?;
                    writer.write_audio_sample(index, &bytes)?;
                    report.audio_samples += 1;
                }
            }
            _ => report.audio_skipped += 1,
        }
    }
    Ok(())
}

/// Write one timed-text (`sbtl`/`tx3g`) subtitle track into `writer`.
fn write_subtitle_track_to_mp4(
    track: &LoadedTrack,
    width: u32,
    height: u32,
    writer: &mut crate::media_pipeline::mp4::Mp4Writer,
    report: &mut InjectReport,
) -> R<()> {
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
    Ok(())
}

/// Mux a caption track into a staged MP4, carrying the video and audio of a
/// recording through unchanged.
///
/// The container carries playback-only metadata: no encoder string, no tool
/// name and no host identity ride into the file. The geometry and the
/// picture rate come from the recording when one is named; a caption-only
/// file carries the caption track and no raster at all.
fn inject_mp4(
    track: &LoadedTrack,
    video: Option<&Path>,
    staged_output: &Path,
    style: &Style,
    yolo: bool,
) -> R<InjectReport> {
    if let Some(video_path) = video {
        if same_path(video_path, staged_output) {
            return Err("The video and the output are the same file".into());
        }
    }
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
        staged_output,
        raster_width,
        raster_height,
        fps,
        &tags,
        &[],
    )?;
    let _ = writer.set_picture_rate(rate.0, rate.1);
    if let (Some(tracks), Some(video_path)) = (&source_tracks, video) {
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
            if let Some((primaries, transfer, matrix, full_range)) = video_track.color_description {
                let _ =
                    writer.set_color_info(primaries, transfer, matrix, full_range.unwrap_or(true));
            }
        }
        copy_audio_tracks_to_mp4(tracks, video_path, &mut writer, yolo, &mut report)?;
    }
    // The caption track itself: one timed-text record per cue.
    write_subtitle_track_to_mp4(track, width, height, &mut writer, &mut report)?;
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

/// Stage and atomically publish an MP4 subtitle injection, refusing any input
/// collision before touching disk and preserving any pre-existing destination
/// on error.
fn staged_inject_mp4(
    track: &LoadedTrack,
    video: Option<&Path>,
    output: &Path,
    style: &Style,
    overwrite: bool,
    yolo: bool,
) -> R<(InjectReport, u64)> {
    if let Some(video_path) = video {
        if same_path(video_path, output) {
            return Err("The video and the output are the same file".into());
        }
    }
    refuse_existing(output, "output", overwrite)?;
    let staged = unique_staged_path(output, "mp4")?;
    let report = match inject_mp4(track, video, &staged, style, yolo) {
        Ok(report) => report,
        Err(error) => {
            let _ = std::fs::remove_file(&staged);
            return Err(error);
        }
    };
    let written = publish_staged_file(&staged, output, "caption mp4", overwrite)?;
    Ok((report, written))
}

/// Stage and atomically publish a burned MP4/MOV video (optionally embedding
/// the MP4 `sbtl`/`tx3g` timed-text subtitle track in the same container).
#[allow(clippy::too_many_arguments)]
fn staged_burn_mp4(
    track: &LoadedTrack,
    video_path: &Path,
    output: &Path,
    container_ext: &str,
    style: &Style,
    embed_subtitle: bool,
    options: &BurnVideoOptions,
    overwrite: bool,
    yolo: bool,
) -> R<(InjectReport, u64)> {
    if same_path(video_path, output) {
        return Err("The video and the output are the same file".into());
    }
    refuse_existing(output, "output", overwrite)?;
    let staged = unique_staged_path(output, "burn-video")?;
    let report = match burn_mp4(
        track,
        video_path,
        &staged,
        container_ext,
        style,
        embed_subtitle,
        options,
        yolo,
    ) {
        Ok(report) => report,
        Err(error) => {
            let _ = std::fs::remove_file(&staged);
            return Err(error);
        }
    };
    let written = publish_staged_file(&staged, output, "burned caption video", overwrite)?;
    Ok((report, written))
}

/// Stage and atomically publish a lossless burned MOV movie via `burn_movie`.
fn staged_burn_mov(
    track: &LoadedTrack,
    video_path: &Path,
    output: &Path,
    style: &Style,
    output_depth: Option<u8>,
    overwrite: bool,
    yolo: bool,
) -> R<(usize, u8, u8, u64)> {
    if same_path(video_path, output) {
        return Err("The video and the output are the same file".into());
    }
    refuse_existing(output, "output", overwrite)?;
    let staged = unique_staged_path(output, "movie")?;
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
    let render = burn_movie(
        video_path,
        output,
        &mut staged_file,
        style,
        track,
        output_depth,
        yolo,
        &|| false,
    );
    drop(staged_file);
    match render {
        Ok((frames, src_depth, out_depth)) => {
            let written = publish_staged_file(&staged, output, "caption movie", overwrite)?;
            Ok((frames, src_depth, out_depth, written))
        }
        Err(error) => {
            let _ = std::fs::remove_file(&staged);
            Err(error)
        }
    }
}

/// Write a set of companion sidecars (`srt`, `vtt`, `ass`, `ttml`) and return
/// measured per-file receipts.
fn write_sidecar_set(
    track: &LoadedTrack,
    source: &Path,
    sidecars: &[(String, PathBuf)],
    strip_metadata: bool,
    overwrite: bool,
) -> R<Vec<Value>> {
    let mut receipts = Vec::with_capacity(sidecars.len());
    for (fmt, path) in sidecars {
        write_sidecar(track, source, path, fmt, strip_metadata, overwrite)?;
        let written = std::fs::metadata(path)
            .map_err(|error| format!("Cannot verify {}: {error}", path.display()))?
            .len();
        receipts.push(json!({
            "format": fmt,
            "output": path.display().to_string(),
            "bytes": written,
            "sha256": sha256_file(path)?,
        }));
    }
    Ok(receipts)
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
    let _lease = reserve_budget(
        rendered.canvas.rgb.len() as u64 * 4,
        "caption picture",
        yolo,
    )?;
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

/// Burn the caption into video pictures and write a picture or a movie,
/// optionally producing an embedded MP4 subtitle track and any requested
/// sidecar set simultaneously in one operation.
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
    let strip_metadata = bool_field(input, "strip_metadata")?.unwrap_or(true);
    let embed_subtitle = bool_field(input, "embed_subtitle")?.unwrap_or(false);
    let explicit_embedded_output = path_field(input, "embedded_output")?;
    let sidecar_dir = path_field(input, "sidecar_dir")?;
    let sidecar_formats = sidecar_formats_field(input, "sidecars")?;
    let video_options = resolve_burn_video_options(input)?;
    let video = path_field(input, "video")?;

    let extension = output
        .extension()
        .and_then(|value| value.to_str())
        .map(|value| value.to_ascii_lowercase())
        .unwrap_or_default();
    let movie = matches!(extension.as_str(), "mov" | "mp4" | "qt");
    let separate_embedded_output = match explicit_embedded_output {
        Some(path) => Some(path),
        None if embed_subtitle && matches!(extension.as_str(), "mov" | "qt") => {
            Some(default_embedded_mp4_path(&output))
        }
        None => None,
    };
    let sidecar_paths = resolve_sidecar_paths(&output, sidecar_dir.as_deref(), &sidecar_formats)?;

    // Preflight every destination before writing any file.
    refuse_existing(&output, "output", overwrite)?;
    if let Some(ref emb) = separate_embedded_output {
        refuse_existing(emb, "embedded_output", overwrite)?;
    }
    for (fmt, path) in &sidecar_paths {
        refuse_existing(path, &format!("sidecar ({fmt})"), overwrite)?;
    }

    if movie {
        let video_path = video.as_ref().ok_or_else(|| {
            "The burn action writes a movie; the video names the recording to burn into".to_string()
        })?;
        let use_direct_container = extension == "mp4"
            || matches!(
                video_options.codec,
                BurnVideoCodec::Hevc
                    | BurnVideoCodec::ProRes
                    | BurnVideoCodec::ProRes4444
                    | BurnVideoCodec::ProRes4444Xq
                    | BurnVideoCodec::H264
            );
        let mut receipt = if use_direct_container {
            let embed_in_primary = embed_subtitle && extension == "mp4";
            let (report, written) = staged_burn_mp4(
                &track,
                video_path,
                &output,
                &extension,
                &style,
                embed_in_primary,
                &video_options,
                overwrite,
                yolo,
            )?;
            json!({
                "operation": "caption_burn_in",
                "action": "burn",
                "source": source.display().to_string(),
                "source_kind": track.kind.word(),
                "video": video_path.display().to_string(),
                "output": output.display().to_string(),
                "output_format": extension,
                "codec": report.codec,
                "source_bit_depth": report.source_bit_depth,
                "bit_depth": report.bit_depth,
                "rate_control": report.rate_control,
                "bitrate_kbps": report.bitrate_kbps,
                "quality": report.quality,
                "gop": report.gop,
                "workers": report.workers,
                "execution_device": report.execution_device,
                "execution_engine": report.execution_engine,
                "burned": true,
                "embedded_subtitle": embed_in_primary || separate_embedded_output.is_some(),
                "frames": report.video_samples,
                "video_samples": report.video_samples,
                "audio_tracks": report.audio_tracks,
                "audio_samples": report.audio_samples,
                "audio_skipped": report.audio_skipped,
                "subtitle_samples": report.subtitle_samples,
                "picture_rate": report.picture_rate.map(|(numerator, denominator)| {
                    json!({ "numerator": numerator, "denominator": denominator })
                }),
                "timestamp_ms": timestamp_ms,
                "cue_count": track.cues.len(),
                "strip_metadata": strip_metadata,
                "bytes": written,
                "sha256": sha256_file(&output)?,
                "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
            })
        } else {
            let (frames, src_depth, out_depth, written) = staged_burn_mov(
                &track,
                video_path,
                &output,
                &style,
                video_options.output_depth,
                overwrite,
                yolo,
            )?;
            json!({
                "operation": "caption_burn_in",
                "action": "burn",
                "source": source.display().to_string(),
                "source_kind": track.kind.word(),
                "video": video_path.display().to_string(),
                "output": output.display().to_string(),
                "output_format": "mov",
                "codec": "png",
                "source_bit_depth": src_depth,
                "bit_depth": out_depth,
                "rate_control": "lossless",
                "gop": 1,
                "burned": true,
                "embedded_subtitle": separate_embedded_output.is_some(),
                "frames": frames,
                "timestamp_ms": timestamp_ms,
                "cue_count": track.cues.len(),
                "bytes": written,
                "sha256": sha256_file(&output)?,
                "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
            })
        };

        if let Some(ref emb_path) = separate_embedded_output {
            let (emb_report, emb_written) = staged_inject_mp4(
                &track,
                Some(video_path.as_path()),
                emb_path,
                &style,
                overwrite,
                yolo,
            )?;
            receipt["embedded_output"] = json!({
                "output": emb_path.display().to_string(),
                "output_format": "mp4",
                "video_samples": emb_report.video_samples,
                "audio_tracks": emb_report.audio_tracks,
                "audio_samples": emb_report.audio_samples,
                "audio_skipped": emb_report.audio_skipped,
                "subtitle_samples": emb_report.subtitle_samples,
                "picture_rate": emb_report.picture_rate.map(|(numerator, denominator)| {
                    json!({ "numerator": numerator, "denominator": denominator })
                }),
                "bytes": emb_written,
                "sha256": sha256_file(emb_path)?,
            });
        }
        if !sidecar_paths.is_empty() {
            let sidecar_receipts =
                write_sidecar_set(&track, &source, &sidecar_paths, strip_metadata, overwrite)?;
            receipt["sidecars"] = Value::Array(sidecar_receipts);
        }
        return Ok(receipt);
    }
    if !movie && extension != "ppm" {
        return Err(format!(
            "The burn action writes a .ppm picture or a .mov, .mp4 or .qt movie, got {extension:?}"
        ));
    }
    let rendered = build_canvas(input, &style, &track, timestamp_ms)?;
    let _lease = reserve_budget(
        rendered.canvas.rgb.len() as u64 * 4,
        "caption picture",
        yolo,
    )?;
    let bytes = rendered.canvas.to_ppm();
    let written = staged_write(&output, &bytes, "caption picture", overwrite)?;
    let mut receipt = json!({
        "operation": "caption_burn_in",
        "action": "burn",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "video": video.as_ref().map(|path| path.display().to_string()),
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
    });
    if let Some(ref emb_path) = separate_embedded_output {
        let (emb_report, emb_written) =
            staged_inject_mp4(&track, video.as_deref(), emb_path, &style, overwrite, yolo)?;
        receipt["embedded_output"] = json!({
            "output": emb_path.display().to_string(),
            "output_format": "mp4",
            "video_samples": emb_report.video_samples,
            "audio_tracks": emb_report.audio_tracks,
            "audio_samples": emb_report.audio_samples,
            "audio_skipped": emb_report.audio_skipped,
            "subtitle_samples": emb_report.subtitle_samples,
            "bytes": emb_written,
            "sha256": sha256_file(emb_path)?,
        });
    }
    if !sidecar_paths.is_empty() {
        let sidecar_receipts =
            write_sidecar_set(&track, &source, &sidecar_paths, strip_metadata, overwrite)?;
        receipt["sidecars"] = Value::Array(sidecar_receipts);
    }
    Ok(receipt)
}

/// Mux the caption track into a sidecar or an MP4, optionally burning captions
/// into video and emitting any requested sidecar set simultaneously.
fn inject_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let output = required_path(input, "output", "caption burn-in")?;
    let format = choice_field(input, "format", FORMATS)?
        .ok_or("The inject action names the output format with format")?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let strip_metadata = bool_field(input, "strip_metadata")?.unwrap_or(true);
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    let burn_in = bool_field(input, "burn_in")?.unwrap_or(false);
    let burned_output = path_field(input, "burned_output")?;
    let sidecar_dir = path_field(input, "sidecar_dir")?;
    let sidecar_formats = sidecar_formats_field(input, "sidecars")?;
    let video_options = resolve_burn_video_options(input)?;
    let video = path_field(input, "video")?;

    let sidecar_paths = resolve_sidecar_paths(&output, sidecar_dir.as_deref(), &sidecar_formats)?;

    // Preflight all destinations before touching disk.
    refuse_existing(&output, "output", overwrite)?;
    if let Some(ref b_out) = burned_output {
        refuse_existing(b_out, "burned_output", overwrite)?;
    }
    for (fmt, path) in &sidecar_paths {
        refuse_existing(path, &format!("sidecar ({fmt})"), overwrite)?;
    }

    let style = resolve_style(input)?;
    let track = load_track(&source, &channel)?;
    if format == "mp4" {
        let burn_into_primary = burn_in && burned_output.is_none();
        let (report, written) = if burn_into_primary {
            let video_path = video.as_deref().ok_or_else(|| {
                "Burning captions into an injected MP4 requires video".to_string()
            })?;
            staged_burn_mp4(
                &track,
                video_path,
                &output,
                "mp4",
                &style,
                true,
                &video_options,
                overwrite,
                yolo,
            )?
        } else {
            staged_inject_mp4(&track, video.as_deref(), &output, &style, overwrite, yolo)?
        };
        let mut receipt = json!({
            "operation": "caption_burn_in",
            "action": "inject",
            "source": source.display().to_string(),
            "source_kind": track.kind.word(),
            "video": video.as_ref().map(|path| path.display().to_string()),
            "output": output.display().to_string(),
            "output_format": "mp4",
            "codec": report.codec,
            "source_bit_depth": report.source_bit_depth,
            "bit_depth": report.bit_depth,
            "rate_control": report.rate_control,
            "bitrate_kbps": report.bitrate_kbps,
            "quality": report.quality,
            "gop": report.gop,
            "workers": report.workers,
            "execution_device": report.execution_device,
            "execution_engine": report.execution_engine,
            "burned": burn_into_primary || burned_output.is_some(),
            "embedded_subtitle": true,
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
        });
        if let Some(ref b_out) = burned_output {
            let video_path = video
                .as_deref()
                .ok_or_else(|| "Writing burned_output requires video".to_string())?;
            let b_ext = b_out
                .extension()
                .and_then(|v| v.to_str())
                .map(|v| v.to_ascii_lowercase())
                .unwrap_or_default();
            if b_ext == "mp4"
                || (matches!(b_ext.as_str(), "mov" | "qt")
                    && matches!(
                        video_options.codec,
                        BurnVideoCodec::Hevc
                            | BurnVideoCodec::ProRes
                            | BurnVideoCodec::ProRes4444
                            | BurnVideoCodec::ProRes4444Xq
                            | BurnVideoCodec::H264
                    ))
            {
                let (b_report, b_written) = staged_burn_mp4(
                    &track,
                    video_path,
                    b_out,
                    &b_ext,
                    &style,
                    false,
                    &video_options,
                    overwrite,
                    yolo,
                )?;
                receipt["burned_output"] = json!({
                    "output": b_out.display().to_string(),
                    "output_format": b_ext,
                    "codec": b_report.codec,
                    "bit_depth": b_report.bit_depth,
                    "gop": b_report.gop,
                    "frames": b_report.video_samples,
                    "bytes": b_written,
                    "sha256": sha256_file(b_out)?,
                });
            } else if matches!(b_ext.as_str(), "mov" | "qt") {
                let (frames, _src_depth, out_depth, b_written) = staged_burn_mov(
                    &track,
                    video_path,
                    b_out,
                    &style,
                    video_options.output_depth,
                    overwrite,
                    yolo,
                )?;
                receipt["burned_output"] = json!({
                    "output": b_out.display().to_string(),
                    "output_format": "mov",
                    "codec": "png",
                    "bit_depth": out_depth,
                    "gop": 1,
                    "frames": frames,
                    "bytes": b_written,
                    "sha256": sha256_file(b_out)?,
                });
            } else {
                return Err(format!(
                    "The burned_output path must end in .mp4, .mov or .qt, got {b_ext:?}"
                ));
            }
        }
        if !sidecar_paths.is_empty() {
            let sidecar_receipts =
                write_sidecar_set(&track, &source, &sidecar_paths, strip_metadata, overwrite)?;
            receipt["sidecars"] = Value::Array(sidecar_receipts);
        }
        return Ok(receipt);
    }
    write_sidecar(&track, &source, &output, &format, strip_metadata, overwrite)?;
    let written = std::fs::metadata(&output)
        .map_err(|error| format!("Cannot verify {}: {error}", output.display()))?
        .len();
    let mut receipt = json!({
        "operation": "caption_burn_in",
        "action": "inject",
        "source": source.display().to_string(),
        "source_kind": track.kind.word(),
        "video": video.as_ref().map(|path| path.display().to_string()),
        "output": output.display().to_string(),
        "output_format": format,
        "cue_count": track.cues.len(),
        "subtitle_samples": track.cues.len(),
        "strip_metadata": strip_metadata,
        "bytes": written,
        "sha256": sha256_file(&output)?,
        "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
    });
    if !sidecar_paths.is_empty() {
        let sidecar_receipts =
            write_sidecar_set(&track, &source, &sidecar_paths, strip_metadata, overwrite)?;
        receipt["sidecars"] = Value::Array(sidecar_receipts);
    }
    Ok(receipt)
}

/// Decode a CEA capture into a caption sidecar (and optional companion sidecars).
fn decode_cea_action(input: &Value) -> R<Value> {
    let source = required_path(input, "source", "caption burn-in")?;
    let output = required_path(input, "output", "caption burn-in")?;
    let format = choice_field(input, "format", FORMATS)?
        .ok_or("The decode_cea action names the output format with format")?;
    let channel = text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into());
    let strip_metadata = bool_field(input, "strip_metadata")?.unwrap_or(true);
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    let sidecar_dir = path_field(input, "sidecar_dir")?;
    let sidecar_formats = sidecar_formats_field(input, "sidecars")?;
    let sidecar_paths = resolve_sidecar_paths(&output, sidecar_dir.as_deref(), &sidecar_formats)?;
    refuse_existing(&output, "output", overwrite)?;
    for (fmt, path) in &sidecar_paths {
        refuse_existing(path, &format!("sidecar ({fmt})"), overwrite)?;
    }
    let track = load_track(&source, &channel)?;
    let packet_count = match track.kind {
        TrackKind::Sidecar => 0,
        TrackKind::Cea608 | TrackKind::Cea708 => std::fs::read_to_string(&source)
            .map(|text| {
                parse_cea_capture(&text, track.kind == TrackKind::Cea708)
                    .map(|packets| packets.len())
                    .unwrap_or(0)
            })
            .unwrap_or(0),
    };
    write_sidecar(&track, &source, &output, &format, strip_metadata, overwrite)?;
    let written = std::fs::metadata(&output)
        .map_err(|error| format!("Cannot verify {}: {error}", output.display()))?
        .len();
    let mut receipt = json!({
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
    });
    if !sidecar_paths.is_empty() {
        let sidecar_receipts =
            write_sidecar_set(&track, &source, &sidecar_paths, strip_metadata, overwrite)?;
        receipt["sidecars"] = Value::Array(sidecar_receipts);
    }
    Ok(receipt)
}

/// Start (or reconfigure) the live capture caption burn-in session and persist
/// it durably so subsequent CLI invocations and live capture sinks share it.
fn live_start_action(input: &Value, runtime: LiveRuntimeMode) -> R<Value> {
    let source = path_field(input, "source")?;
    let config = LiveCaptionConfig {
        style: resolve_style(input)?,
        cea_channel: text_field(input, "cea_channel")?.unwrap_or_else(|| "cc1".into()),
        burn_in: bool_field(input, "burn_in")?.unwrap_or(true),
        embed_subtitle: bool_field(input, "embed_subtitle")?.unwrap_or(false),
        sidecars: sidecar_formats_field(input, "sidecars")?,
        sidecar_dir: path_field(input, "sidecar_dir")?,
        output: path_field(input, "output")?,
        embedded_output: path_field(input, "embedded_output")?,
        strip_metadata: bool_field(input, "strip_metadata")?.unwrap_or(true),
        overwrite: bool_field(input, "overwrite")?.unwrap_or(false),
        yolo: bool_field(input, "yolo")?.unwrap_or(false),
    };
    let store = lock_live_session_store()?;
    let mut session = LiveCaptionSession::new(config, source.as_deref())?;
    session.persisted = true;
    let snapshot = session.build_checkpoint_snapshot(session.checkpoint_seq);
    let (state_path, written) =
        write_checkpoint_snapshot_locked(&store, &snapshot, session.config.yolo)?;
    session.persisted_path = Some(state_path.clone());
    session.checkpoint_bytes = written;
    session.journal_offset = 0;
    #[cfg(test)]
    {
        session.test_checkpoint_writes = 1;
        session.test_bytes_written = written;
    }
    let status = session.status_json_with_runtime(None, runtime, Some(&state_path));
    set_active_live_session(Some(Arc::new(Mutex::new(session))));
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "live_start",
        "live": status,
    }))
}

enum ParsedLiveIngestOp {
    SeiTriplets {
        triplets: Vec<[u8; 3]>,
        triplets_hex: String,
        pts_ms: u64,
    },
    Cea708 {
        service: u8,
        payload: Vec<u8>,
        payload_hex: String,
        pts_ms: u64,
    },
    Cea608 {
        channel: u8,
        payload: Vec<u8>,
        payload_hex: String,
        pts_ms: u64,
    },
    LiveCue {
        start_ms: u64,
        end_ms: u64,
        text: String,
    },
}

fn parse_one_live_item(
    item: &Value,
    default_channel: &str,
    default_pts_ms: u64,
    ops: &mut Vec<ParsedLiveIngestOp>,
) -> R<u64> {
    let timestamp_ms = uint_field(item, "timestamp_ms")?.unwrap_or(default_pts_ms);
    let channel = text_field(item, "cea_channel")?.unwrap_or_else(|| default_channel.to_string());
    let mut next_pts = default_pts_ms.max(timestamp_ms);
    if let Some(sei_hex) = text_field(item, "sei_hex")? {
        let bytes = parse_hex_bytes(&sei_hex, "sei_hex")?;
        let mut triplets = crate::captions_operation::extract_annexb_sei_triplets(&bytes, false);
        if triplets.is_empty() {
            triplets =
                crate::captions_operation::extract_length_prefixed_sei_triplets(&bytes, 4, false);
        }
        if !triplets.is_empty() {
            let mut flat = Vec::with_capacity(triplets.len() * 3);
            for t in &triplets {
                flat.extend_from_slice(t);
            }
            ops.push(ParsedLiveIngestOp::SeiTriplets {
                triplets,
                triplets_hex: encode_hex_bytes(&flat),
                pts_ms: timestamp_ms,
            });
        }
    }
    if let Some(packet_hex) = text_field(item, "packet_hex")? {
        let payload = parse_hex_bytes(&packet_hex, "packet_hex")?;
        let payload_hex = encode_hex_bytes(&payload);
        if channel == "708" {
            let service = uint_field(item, "service")?
                .and_then(|v| u8::try_from(v).ok())
                .unwrap_or(1);
            ops.push(ParsedLiveIngestOp::Cea708 {
                service,
                payload,
                payload_hex,
                pts_ms: timestamp_ms,
            });
        } else {
            let ch_num = match channel.as_str() {
                "cc1" => 1u8,
                "cc2" => 2,
                "cc3" => 3,
                "cc4" => 4,
                _ => 1,
            };
            ops.push(ParsedLiveIngestOp::Cea608 {
                channel: ch_num,
                payload,
                payload_hex,
                pts_ms: timestamp_ms,
            });
        }
    }
    if let Some(text) = text_field(item, "text")? {
        let duration_ms = uint_field(item, "duration_ms")?.unwrap_or(2_000).max(1);
        let end_ms = timestamp_ms.saturating_add(duration_ms);
        next_pts = next_pts.max(end_ms);
        ops.push(ParsedLiveIngestOp::LiveCue {
            start_ms: timestamp_ms,
            end_ms,
            text,
        });
    }
    Ok(next_pts)
}

/// Ingest live incoming CEA-608/708 packets, SEI NAL bytes, or live text cues
/// into the active (in-memory or persisted) live caption burn-in session.
fn live_ingest_action(input: &Value, runtime: LiveRuntimeMode) -> R<Value> {
    let store = lock_live_session_store()?;
    let (session, state_path) = sync_live_session_locked(&store)?
        .ok_or("No live caption burn-in session is active; start one with live_start")?;
    let (default_channel, initial_pts) = {
        let guard = session.lock().unwrap_or_else(|error| error.into_inner());
        (guard.config.cea_channel.clone(), guard.last_pts_ms)
    };
    let mut ops = Vec::new();
    let mut running_pts = parse_one_live_item(input, &default_channel, initial_pts, &mut ops)?;
    if let Some(Value::Array(items)) = input.get("packets") {
        for item in items {
            running_pts = parse_one_live_item(item, &default_channel, running_pts, &mut ops)?;
        }
    }
    if ops.is_empty() {
        return Err("The live_ingest action requires packet_hex, sei_hex, text, or packets".into());
    }
    let count = ops.len();
    let mut records = Vec::with_capacity(count);
    let (should_persist, yolo) = {
        let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
        for op in ops {
            match op {
                ParsedLiveIngestOp::SeiTriplets {
                    triplets,
                    triplets_hex,
                    pts_ms,
                } => {
                    let _ = guard.ingest_sei_triplets(&triplets, pts_ms);
                    records.push(PersistedJournalRecord {
                        session_id: guard.session_id,
                        revision: guard.revision,
                        entry: PersistedJournalEntry::SeiTriplets {
                            triplets_hex,
                            pts_ms,
                        },
                    });
                }
                ParsedLiveIngestOp::Cea708 {
                    service,
                    payload,
                    payload_hex,
                    pts_ms,
                } => {
                    let _ = guard.ingest_cea708_packet(service, &payload, pts_ms);
                    records.push(PersistedJournalRecord {
                        session_id: guard.session_id,
                        revision: guard.revision,
                        entry: PersistedJournalEntry::Cea708 {
                            service,
                            payload_hex,
                            pts_ms,
                        },
                    });
                }
                ParsedLiveIngestOp::Cea608 {
                    channel,
                    payload,
                    payload_hex,
                    pts_ms,
                } => {
                    let _ = guard.ingest_cea608_packet(channel, &payload, pts_ms);
                    records.push(PersistedJournalRecord {
                        session_id: guard.session_id,
                        revision: guard.revision,
                        entry: PersistedJournalEntry::Cea608 {
                            channel,
                            payload_hex,
                            pts_ms,
                        },
                    });
                }
                ParsedLiveIngestOp::LiveCue {
                    start_ms,
                    end_ms,
                    text,
                } => {
                    guard.ingest_live_cue(start_ms, end_ms, text.clone());
                    records.push(PersistedJournalRecord {
                        session_id: guard.session_id,
                        revision: guard.revision,
                        entry: PersistedJournalEntry::LiveCue {
                            start_ms,
                            end_ms,
                            text,
                        },
                    });
                }
            }
        }
        (guard.persisted || state_path.is_some(), guard.config.yolo)
    };

    let persisted_path = if should_persist {
        let written = append_journal_records_locked(&store, &records, yolo)?;
        let saved = live_session_state_path();
        {
            let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
            guard.persisted = true;
            guard.persisted_path = Some(saved.clone());
            guard.journal_offset = guard.journal_offset.saturating_add(written);
            #[cfg(test)]
            {
                guard.test_journal_appends = guard.test_journal_appends.saturating_add(1);
                guard.test_bytes_written = guard.test_bytes_written.saturating_add(written);
            }
        }
        maybe_compact_session_locked(&store, &session, false)?;
        Some(saved)
    } else {
        None
    };

    let ts = uint_field(input, "timestamp_ms")?;
    let status = {
        let guard = session.lock().unwrap_or_else(|error| error.into_inner());
        guard.status_json_with_runtime(ts, runtime, persisted_path.as_deref())
    };
    Ok(json!({
        "operation": "caption_burn_in",
        "action": "live_ingest",
        "ingested": count,
        "live": status,
    }))
}

/// Report the active live caption burn-in session state truthfully across
/// persistent runtimes and one-shot CLI invocations.
fn live_status_action(input: &Value, runtime: LiveRuntimeMode) -> R<Value> {
    let ts = uint_field(input, "timestamp_ms")?;
    let state_path = live_session_state_path();
    let active = if active_live_session().is_some() || state_path.exists() {
        let store = lock_live_session_store()?;
        sync_live_session_locked(&store)?
    } else {
        None
    };
    match active {
        Some((session, persisted_path)) => {
            let guard = session.lock().unwrap_or_else(|error| error.into_inner());
            Ok(json!({
                "operation": "caption_burn_in",
                "action": "live_status",
                "live": guard.status_json_with_runtime(ts, runtime, persisted_path.as_deref()),
            }))
        }
        None => Ok(json!({
            "operation": "caption_burn_in",
            "action": "live_status",
            "live": {
                "active": false,
                "persisted": false,
                "runtime": runtime.word(),
                "capture_attached": false,
                "packets_ingested": 0,
                "frames_processed": 0,
                "frames_burned": 0,
                "glyphs_burned": 0,
                "cue_count": 0,
                "visible": [],
            },
        })),
    }
}

/// Stop and flush the active live caption burn-in session, writing any
/// requested embedded MP4 subtitle track and companion sidecars simultaneously.
/// State is cleared only after all output preflight checks and writes succeed.
fn live_stop_action(input: &Value, runtime: LiveRuntimeMode) -> R<Value> {
    let store = lock_live_session_store()?;
    let Some((session, persisted_path)) = sync_live_session_locked(&store)? else {
        return Ok(json!({
            "operation": "caption_burn_in",
            "action": "live_stop",
            "was_active": false,
            "runtime": runtime.word(),
            "cue_count": 0,
        }));
    };
    let (
        track,
        cfg,
        source_path,
        packets_ingested,
        frames_processed,
        frames_burned,
        glyphs_burned,
        was_persisted,
    ) = {
        let guard = session.lock().unwrap_or_else(|error| error.into_inner());
        let flush_at = uint_field(input, "timestamp_ms")?.unwrap_or(guard.last_pts_ms);
        let track = guard.snapshot_track(flush_at);
        (
            track,
            guard.config.clone(),
            guard.source_path.clone(),
            guard.packets_ingested,
            guard.frames_processed,
            guard.frames_burned,
            guard.glyphs_burned,
            guard.persisted || persisted_path.is_some(),
        )
    };
    let video = path_field(input, "video")?;
    let output = path_field(input, "output")?.or_else(|| cfg.output.clone());
    let embedded_output =
        path_field(input, "embedded_output")?.or_else(|| cfg.embedded_output.clone());
    let embed_subtitle = bool_field(input, "embed_subtitle")?.unwrap_or(cfg.embed_subtitle);
    let req_sidecars = sidecar_formats_field(input, "sidecars")?;
    let sidecars = if req_sidecars.is_empty() {
        cfg.sidecars.clone()
    } else {
        req_sidecars
    };
    let sidecar_dir = path_field(input, "sidecar_dir")?.or_else(|| cfg.sidecar_dir.clone());
    let strip_metadata = bool_field(input, "strip_metadata")?.unwrap_or(cfg.strip_metadata);
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(cfg.overwrite);
    let yolo = bool_field(input, "yolo")?.unwrap_or(cfg.yolo);
    let style = cfg.style.clone();

    let mp4_target = embedded_output.or_else(|| if embed_subtitle { output.clone() } else { None });
    let sidecar_anchor = output.as_deref().or(mp4_target.as_deref());
    let sidecar_paths = match sidecar_anchor {
        Some(anchor) if !sidecars.is_empty() => {
            resolve_sidecar_paths(anchor, sidecar_dir.as_deref(), &sidecars)?
        }
        _ => Vec::new(),
    };

    if let Some(ref mp4_path) = mp4_target {
        if let Some(ref vid) = video {
            if same_path(vid, mp4_path) {
                return Err("The video and the output are the same file".into());
            }
        }
        refuse_existing(mp4_path, "output", overwrite)?;
    }
    for (fmt, path) in &sidecar_paths {
        refuse_existing(path, &format!("sidecar ({fmt})"), overwrite)?;
    }

    let mut receipt = json!({
        "operation": "caption_burn_in",
        "action": "live_stop",
        "was_active": true,
        "persisted_cleared": was_persisted,
        "runtime": runtime.word(),
        "cea_channel": cfg.cea_channel,
        "source_kind": track.kind.word(),
        "packets_ingested": packets_ingested,
        "frames_processed": frames_processed,
        "frames_burned": frames_burned,
        "glyphs_burned": glyphs_burned,
        "cue_count": track.cues.len(),
        "cues": track.cues.iter().map(cue_json).collect::<Vec<_>>(),
        "budget": if budget_unbounded(yolo) { "unbounded" } else { "charged" },
    });

    if let Some(ref mp4_path) = mp4_target {
        let (report, written) =
            staged_inject_mp4(&track, video.as_deref(), mp4_path, &style, overwrite, yolo)?;
        receipt["embedded_output"] = json!({
            "output": mp4_path.display().to_string(),
            "output_format": "mp4",
            "video_samples": report.video_samples,
            "audio_tracks": report.audio_tracks,
            "audio_samples": report.audio_samples,
            "subtitle_samples": report.subtitle_samples,
            "bytes": written,
            "sha256": sha256_file(mp4_path)?,
        });
    }
    if !sidecar_paths.is_empty() {
        let sidecar_receipts = write_sidecar_set(
            &track,
            source_path.as_deref().unwrap_or(Path::new("")),
            &sidecar_paths,
            strip_metadata,
            overwrite,
        )?;
        receipt["sidecars"] = Value::Array(sidecar_receipts);
    }

    // Flush the live decoders and clear both in-memory and persisted state only
    // after all outputs have been published safely.
    {
        let mut guard = session.lock().unwrap_or_else(|error| error.into_inner());
        let flush_at = uint_field(input, "timestamp_ms")?.unwrap_or(guard.last_pts_ms);
        let _ = guard.flush(flush_at);
    }
    set_active_live_session(None);
    if was_persisted {
        clear_persisted_live_session_locked(&store)?;
    }
    Ok(receipt)
}

/// Run one caption burn-in request with explicit runtime context.
pub fn operation_with_runtime(input: &Value, runtime: LiveRuntimeMode) -> R<Value> {
    let action = validate_request(input)?;
    match action.as_str() {
        "report" => report_action(input),
        "preview" => preview_action(input),
        "burn" => burn_action(input),
        "inject" => inject_action(input),
        "decode_cea" => decode_cea_action(input),
        "live_start" => live_start_action(input, runtime),
        "live_ingest" => live_ingest_action(input, runtime),
        "live_status" => live_status_action(input, runtime),
        "live_stop" => live_stop_action(input, runtime),
        other => Err(format!("Unknown caption burn-in action {other}")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn colour_parsing_accepts_both_forms() {
        let input = json!({ "fill_color": "#1AB2CE" });
        assert_eq!(
            color_field(&input, "fill_color").unwrap(),
            Some([0x1A, 0xB2, 0xCE])
        );
        let input = json!({ "fill_color": "1AB2CE" });
        assert_eq!(
            color_field(&input, "fill_color").unwrap(),
            Some([0x1A, 0xB2, 0xCE])
        );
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
    fn action_allow_lists_cover_the_shared_style_and_do_not_leak() {
        const SHARED_STYLE_FIELDS: &[&str] = &[
            "action",
            "anchor",
            "background_box",
            "background_color",
            "background_opacity",
            "box_padding_x",
            "box_padding_y",
            "canvas_color",
            "cea_channel",
            "edge_color",
            "edge_opacity",
            "edge_width",
            "fill_color",
            "fill_opacity",
            "font_size",
            "height",
            "line_spacing",
            "margin_x",
            "margin_y",
            "offset_x",
            "offset_y",
            "position",
            "source",
            "width",
            "wrap_chars",
            "yolo",
        ];
        for action in ACTIONS {
            let first = allowed_fields_for_action(action).unwrap();
            let second = allowed_fields_for_action(action).unwrap();
            assert!(
                std::ptr::eq(first.as_ptr(), second.as_ptr()),
                "{action} allow-list must return a static slice without heap allocation"
            );
            assert!(
                first.windows(2).all(|w| w[0] < w[1]),
                "{action} allow-list must be strictly sorted with no duplicates"
            );
            for field in SHARED_STYLE_FIELDS {
                assert!(
                    first.contains(field),
                    "{action} is missing the shared field {field}"
                );
            }
        }
        assert!(allowed_fields_for_action("nope").is_err());
    }

    #[test]
    fn same_path_detects_equivalent_paths_symlinks_and_hardlinks() {
        let dir =
            std::env::temp_dir().join(format!("caption-burn-in-same-path-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let real_sub = dir.join("real");
        std::fs::create_dir_all(&real_sub).unwrap();
        let file = real_sub.join("clip.mp4");
        std::fs::write(&file, b"mp4").unwrap();

        // CurDir segment `./` equivalence.
        assert!(same_path(&file, &real_sub.join(".").join("clip.mp4")));

        #[cfg(unix)]
        {
            // Symlinked parent directory equivalence.
            let link_dir = dir.join("alias");
            std::os::unix::fs::symlink(&real_sub, &link_dir).unwrap();
            assert!(same_path(&file, &link_dir.join("clip.mp4")));
            // Equivalent non-existent output through symlinked directory.
            assert!(same_path(
                &real_sub.join("future.mp4"),
                &link_dir.join("future.mp4")
            ));
            // Hard link equivalence.
            let hard = real_sub.join("hard.mp4");
            std::fs::hard_link(&file, &hard).unwrap();
            assert!(same_path(&file, &hard));
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn live_capture_packet_sink_burns_incoming_cea608_packets_and_writes_sidecars() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::screen_capture::studio::encoder::MemorySink;

        let dir =
            std::env::temp_dir().join(format!("caption-burn-in-live-pkt-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let out_anchor = dir.join("live_capture.mp4");

        let mut cfg = LiveCaptionConfig::default();
        cfg.style.width = 160;
        cfg.style.height = 96;
        cfg.style.font_size = 14;
        cfg.style.fill_color = [255, 255, 255];
        cfg.style.position = Position::Bottom;
        cfg.cea_channel = "cc1".into();
        cfg.burn_in = true;
        cfg.sidecars = vec!["srt".into(), "vtt".into()];
        cfg.output = Some(out_anchor.clone());
        cfg.overwrite = true;

        let session = Arc::new(Mutex::new(LiveCaptionSession::new(cfg, None).unwrap()));
        // Feed live CEA-608 pop-on packets ("HI") at 1000..1030 ms.
        {
            let mut guard = session.lock().unwrap();
            guard.ingest_cea608_packet(1, &[0x14, 0x20], 1000);
            guard.ingest_cea608_packet(1, &[0x48, 0x49], 1010);
            guard.ingest_cea608_packet(1, &[0x14, 0x2F], 1030);
        }
        set_active_live_session(Some(session.clone()));

        let collector = Arc::new(Mutex::new(Vec::<CapturePacket>::new()));
        struct SharedSink(Arc<Mutex<Vec<CapturePacket>>>, MemorySink);
        impl PacketSink for SharedSink {
            fn write_packet(&mut self, packet: &CapturePacket) -> R<()> {
                self.0.lock().unwrap().push(packet.clone());
                self.1.write_packet(packet)
            }
            fn finish(&mut self) -> R<()> {
                self.1.finish()
            }
        }

        let mut sink = CaptionBurnInPacketSink::live(
            Box::new(SharedSink(collector.clone(), MemorySink::default())),
            160,
            96,
            None,
        );

        let black = vec![0u8; 160 * 96 * 4];
        // Frame before EOC stays untouched.
        sink.write_packet(&CapturePacket {
            kind: CapturePacketKind::KeyFrame,
            pts_ms: 500,
            bytes: black.clone(),
        })
        .unwrap();
        // Frame after EOC gets burned live.
        sink.write_packet(&CapturePacket {
            kind: CapturePacketKind::DeltaFrame,
            pts_ms: 1100,
            bytes: black,
        })
        .unwrap();
        sink.finish().unwrap();
        set_active_live_session(None);

        let packets = collector.lock().unwrap();
        assert_eq!(packets.len(), 2);
        let white_before = packets[0]
            .bytes
            .chunks_exact(4)
            .filter(|px| px[0] == 255 && px[1] == 255 && px[2] == 255)
            .count();
        let white_after = packets[1]
            .bytes
            .chunks_exact(4)
            .filter(|px| px[0] == 255 && px[1] == 255 && px[2] == 255)
            .count();
        assert_eq!(
            white_before, 0,
            "frame before live caption arrival stays black"
        );
        assert!(
            white_after > 10,
            "live capture packet after CEA-608 EOC must carry burned glyphs"
        );

        let srt = std::fs::read_to_string(dir.join("live_capture.srt")).unwrap();
        let vtt = std::fs::read_to_string(dir.join("live_capture.vtt")).unwrap();
        assert!(
            srt.contains("HI"),
            "live SRT sidecar carries decoded cue: {srt}"
        );
        assert!(
            vtt.starts_with("WEBVTT") && vtt.contains("HI"),
            "live VTT sidecar carries decoded cue: {vtt}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    static LIVE_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn studio_session_step_burns_active_live_captions_onto_live_capture_packets() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::screen_capture::config::EngineSettings;
        use crate::screen_capture::studio::encoder::MemorySink;
        use crate::screen_capture::studio::scene::SceneSet;
        use crate::screen_capture::studio::{backdrop_source, StudioSession};

        let mut settings = EngineSettings::default();
        settings.studio.fps = 25;
        let mut scenes = SceneSet::default_set();
        scenes.scenes[0].width = 160;
        scenes.scenes[0].height = 96;
        let mut studio = StudioSession::new(&settings, scenes).unwrap();
        studio.registry_mut().register(
            "backdrop",
            Box::new(backdrop_source([0, 0, 0, 255], 160, 96)),
        );

        let collector = Arc::new(Mutex::new(Vec::<CapturePacket>::new()));
        struct SharedSink(Arc<Mutex<Vec<CapturePacket>>>, MemorySink);
        impl PacketSink for SharedSink {
            fn write_packet(&mut self, packet: &CapturePacket) -> R<()> {
                self.0.lock().unwrap().push(packet.clone());
                self.1.write_packet(packet)
            }
            fn finish(&mut self) -> R<()> {
                self.1.finish()
            }
        }
        studio.add_sink(Box::new(SharedSink(
            collector.clone(),
            MemorySink::default(),
        )));

        let mut cfg = LiveCaptionConfig::default();
        cfg.style.width = 160;
        cfg.style.height = 96;
        cfg.style.font_size = 14;
        cfg.style.fill_color = [255, 255, 255];
        cfg.style.position = Position::Bottom;
        cfg.burn_in = true;
        let session = Arc::new(Mutex::new(LiveCaptionSession::new(cfg, None).unwrap()));
        set_active_live_session(Some(session.clone()));

        // First step emits Config packet (no pixels).
        let _ = studio.step(100, None).unwrap();
        // Second step emits KeyFrame at 500 ms before captions arrive.
        let before = studio.step(500, None).unwrap();
        // Ingest live CEA-608 pop-on caption "LIVE" at 1000..1030 ms.
        {
            let mut guard = session.lock().unwrap();
            guard.ingest_cea608_packet(1, &[0x14, 0x20], 1000);
            guard.ingest_cea608_packet(1, &[0x4C, 0x49], 1010);
            guard.ingest_cea608_packet(1, &[0x56, 0x45], 1020);
            guard.ingest_cea608_packet(1, &[0x14, 0x2F], 1030);
        }
        // Third step emits DeltaFrame at 1200 ms with burned live caption.
        let after = studio.step(1200, None).unwrap();
        studio.finish().unwrap();
        set_active_live_session(None);

        let count_white = |bgra: &[u8]| {
            bgra.chunks_exact(4)
                .filter(|px| px[0] == 255 && px[1] == 255 && px[2] == 255)
                .count()
        };
        assert_eq!(count_white(&before.canvas.bgra), 0);
        assert!(
            count_white(&after.canvas.bgra) > 15,
            "StudioSession live canvas must carry burned live CEA-608 glyphs"
        );
        let packets = collector.lock().unwrap();
        let burned_pkt = packets
            .iter()
            .find(|p| p.pts_ms == 1200 && p.kind == CapturePacketKind::DeltaFrame)
            .expect("live DeltaFrame packet reached sink");
        assert!(
            count_white(&burned_pkt.bytes) > 15,
            "live capture packet delivered to sink must carry burned glyphs"
        );
    }

    #[test]
    fn production_caption_burn_in_packet_sink_burns_real_mp4_recording_end_to_end() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        use crate::container_recording::{
            ContainerEncodeOptions, ContainerMediaSink, RecordingContainer, RecordingVideoCodec,
        };
        use crate::media_pipeline::{h264, mp4};
        use crate::screen_capture::config::EngineSettings;
        use crate::screen_capture::studio::scene::SceneSet;
        use crate::screen_capture::studio::{backdrop_source, StudioSession};

        let dir =
            std::env::temp_dir().join(format!("caption-burn-in-prod-mp4-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let mp4_path = dir.join("live_burned_recording.mp4");

        let mut settings = EngineSettings::default();
        settings.studio.fps = 10;
        let mut scenes = SceneSet::default_set();
        scenes.scenes[0].width = 160;
        scenes.scenes[0].height = 96;
        let mut studio = StudioSession::new(&settings, scenes).unwrap();
        studio.registry_mut().register(
            "backdrop",
            Box::new(backdrop_source([0, 0, 0, 255], 160, 96)),
        );

        let mut opts = ContainerEncodeOptions::basic_default(
            RecordingContainer::Mp4,
            160,
            96,
            (10, 1),
            800,
            None,
        );
        opts.video_codec = RecordingVideoCodec::H264;
        let container_sink = ContainerMediaSink::create(&mp4_path, opts).unwrap();

        struct RealMp4Sink(Option<ContainerMediaSink>);
        impl PacketSink for RealMp4Sink {
            fn write_packet(&mut self, packet: &CapturePacket) -> R<()> {
                match packet.kind {
                    CapturePacketKind::KeyFrame | CapturePacketKind::DeltaFrame => self
                        .0
                        .as_mut()
                        .ok_or("sink closed")?
                        .push_bgra(&packet.bytes),
                    CapturePacketKind::Config | CapturePacketKind::Audio => Ok(()),
                }
            }
            fn finish(&mut self) -> R<()> {
                self.0.take().ok_or("sink closed")?.finish()
            }
        }

        // Wire through the exact production CaptionBurnInPacketSink::live adapter
        // with recorded_path so both live pixel burn-in and MP4 subtitle embedding
        // + sidecar flushing happen on real media.
        let burn_sink = CaptionBurnInPacketSink::live(
            Box::new(RealMp4Sink(Some(container_sink))),
            160,
            96,
            Some(mp4_path.clone()),
        );
        studio.add_sink_raw(Box::new(burn_sink));

        let mut cfg = LiveCaptionConfig::default();
        cfg.style.width = 160;
        cfg.style.height = 96;
        cfg.style.font_size = 14;
        cfg.style.fill_color = [255, 255, 255];
        cfg.style.position = Position::Bottom;
        cfg.cea_channel = "cc1".into();
        cfg.burn_in = true;
        cfg.embed_subtitle = true;
        cfg.sidecars = vec!["srt".into(), "vtt".into()];
        cfg.overwrite = true;
        let session = Arc::new(Mutex::new(LiveCaptionSession::new(cfg, None).unwrap()));
        set_active_live_session(Some(session.clone()));

        // Step 0 emits Config; steps at 100..500 ms have no caption yet.
        let _ = studio.step(0, None).unwrap();
        for ms in [100u64, 200, 300, 400, 500] {
            let _ = studio.step(ms, None).unwrap();
        }
        // Ingest live CEA-608 pop-on caption "ON AIR" at 600..650 ms.
        {
            let mut guard = session.lock().unwrap();
            guard.ingest_cea608_packet(1, &[0x14, 0x20], 600);
            guard.ingest_cea608_packet(1, &[0x4F, 0x4E], 610);
            guard.ingest_cea608_packet(1, &[0x20, 0x41], 620);
            guard.ingest_cea608_packet(1, &[0x49, 0x52], 630);
            guard.ingest_cea608_packet(1, &[0x14, 0x2F], 650);
        }
        // Steps at 700..1200 ms burn "ON AIR" live through CaptionBurnInPacketSink.
        for ms in [700u64, 800, 900, 1000, 1100, 1200] {
            let _ = studio.step(ms, None).unwrap();
        }
        studio.finish().unwrap();

        let (processed, burned, glyphs) = {
            let guard = session.lock().unwrap();
            (
                guard.frames_processed,
                guard.frames_burned,
                guard.glyphs_burned,
            )
        };
        set_active_live_session(None);

        assert_eq!(
            processed, 11,
            "all 11 video frames passed through CaptionBurnInPacketSink"
        );
        assert_eq!(burned, 6, "only the 6 post-EOC frames burned live captions");
        assert!(glyphs > 0, "glyphs burned counter must be positive");

        // Decode the real H.264 MP4 from disk and verify burned-in pixels +
        // embedded timed-text subtitle track + companion sidecars.
        let tracks = mp4::read_tracks(&mp4_path).expect("real recorded MP4 parses");
        let video_track = tracks.iter().find(|t| t.is_video()).expect("video track");
        let sub_track = tracks
            .iter()
            .find(|t| t.is_subtitle())
            .expect("embedded sbtl/tx3g subtitle track");
        assert_eq!(video_track.sizes.len(), 11);

        let mut file = std::fs::File::open(&mp4_path).unwrap();
        let mut decoder = h264::BaselineH264Decoder::from_avcc(&video_track.avcc_record).unwrap();
        let mut bright_before = 0usize;
        let mut bright_after = 0usize;
        for idx in 0..video_track.sizes.len() {
            let sample = mp4::read_sample(&mut file, video_track, idx).unwrap();
            let decoded = decoder.decode_avcc_sample(&sample).unwrap();
            if idx == 0 || idx == 8 {
                let mut count = 0usize;
                for row in 60..decoded.height {
                    for col in 0..decoded.width {
                        if decoded.y[row * decoded.width + col] >= 200 {
                            count += 1;
                        }
                    }
                }
                if idx == 0 {
                    bright_before = count;
                } else {
                    bright_after = count;
                }
            }
        }
        assert_eq!(bright_before, 0, "pre-caption MP4 frame must stay dark");
        assert!(
            bright_after > 20,
            "post-EOC MP4 frame must carry burned-in bright caption pixels (got {bright_after})"
        );

        let mut found_sub = false;
        for idx in 0..sub_track.sizes.len() {
            let sample = mp4::read_sample(&mut file, sub_track, idx).unwrap();
            if sample.len() >= 2 {
                let len = u16::from_be_bytes([sample[0], sample[1]]) as usize;
                if sample.len() == 2 + len {
                    let text = String::from_utf8(sample[2..].to_vec()).unwrap();
                    if text.contains("ON AIR") {
                        found_sub = true;
                    }
                }
            }
        }
        assert!(found_sub, "embedded MP4 subtitle track must carry ON AIR");

        let srt = std::fs::read_to_string(dir.join("live_burned_recording.srt")).unwrap();
        let vtt = std::fs::read_to_string(dir.join("live_burned_recording.vtt")).unwrap();
        assert!(
            srt.contains("ON AIR"),
            "SRT sidecar must contain ON AIR: {srt}"
        );
        assert!(
            vtt.contains("ON AIR"),
            "VTT sidecar must contain ON AIR: {vtt}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn burn_mp4_encoder_config_passes_requested_bitrate_through_without_floor() {
        for requested in [0u32, 1, 16, 24, 32, 48, 63, 64, 800, 12_000] {
            let cfg = burn_mp4_encoder_config(320, 180, 25, Some(requested), 50_000, 25);
            assert_eq!(
                cfg.bitrate_kbps, requested,
                "requested bitrate_kbps={requested} must pass through unchanged"
            );
        }
        let auto = burn_mp4_encoder_config(320, 180, 25, None, 250_000, 25);
        assert_eq!(auto.bitrate_kbps, 2_000);
    }

    struct ScopedDataDir {
        dir: PathBuf,
        prev: Option<std::ffi::OsString>,
    }

    impl ScopedDataDir {
        fn new(label: &str) -> Self {
            static SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
            let seq = SEQ.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let dir = std::env::temp_dir().join(format!(
                "caption-burn-in-{label}-{}-{seq}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let prev = std::env::var_os("DISC_LIBRARY_DATA");
            std::env::set_var("DISC_LIBRARY_DATA", &dir);
            set_active_live_session(None);
            Self { dir, prev }
        }
    }

    impl Drop for ScopedDataDir {
        fn drop(&mut self) {
            set_active_live_session(None);
            match &self.prev {
                Some(val) => std::env::set_var("DISC_LIBRARY_DATA", val),
                None => std::env::remove_var("DISC_LIBRARY_DATA"),
            }
            let _ = std::fs::remove_dir_all(&self.dir);
        }
    }

    /// Encode an ASCII caption string into ATSC A/53 Field-1 CEA-608 pop-on
    /// `cc_data()` 3-byte triplets (RCL -> ENM -> text pairs -> EOC).
    fn cea608_pop_on_triplets(text: &str) -> Vec<[u8; 3]> {
        let mut triplets = vec![[0xFC, 0x14, 0x20], [0xFC, 0x14, 0x2E]];
        let bytes = text.as_bytes();
        let mut i = 0usize;
        while i < bytes.len() {
            let b1 = bytes[i];
            let b2 = bytes.get(i + 1).copied().unwrap_or(0x00);
            triplets.push([0xFC, b1, b2]);
            i += 2;
        }
        triplets.push([0xFC, 0x14, 0x2F]);
        triplets
    }

    #[test]
    fn concurrent_live_sei_ingest_counter_sync_and_rpc_never_deadlock() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _data = ScopedDataDir::new("deadlock-regression");

        let started = operation_with_runtime(
            &json!({
                "action": "live_start",
                "cea_channel": "cc1",
                "burn_in": true,
                "font_size": 14,
                "position": "bottom",
            }),
            LiveRuntimeMode::PersistentServer,
        )
        .expect("live_start succeeds");
        assert_eq!(started["live"]["active"], json!(true));

        let session = active_live_session().expect("active live session registered");
        let done = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let barrier = Arc::new(std::sync::Barrier::new(3));

        // Watchdog ensures a reintroduced lock-order deadlock fails loudly
        // instead of hanging the test runner forever.
        let done_watch = done.clone();
        let watchdog = std::thread::spawn(move || {
            let deadline = Instant::now() + Duration::from_secs(20);
            while !done_watch.load(std::sync::atomic::Ordering::Acquire) {
                if Instant::now() >= deadline {
                    panic!(
                        "DEADLOCK DETECTED: concurrent live SEI ingest, counter sync, and RPC calls did not complete within 20s"
                    );
                }
                std::thread::sleep(Duration::from_millis(25));
            }
        });

        // Thread 1: media source path (`ingest_active_live_sei_triplets`).
        // Before the fix, this acquired `session` mutex first and then the
        // persisted store lock, deadlocking against RPC threads.
        let b1 = barrier.clone();
        let t1 = std::thread::spawn(move || {
            b1.wait();
            for i in 0u64..80 {
                let triplets = cea608_pop_on_triplets(&format!("S{i:02}"));
                ingest_active_live_sei_triplets(&triplets, 1_000 + i * 20);
            }
        });

        // Thread 2: RPC `live_ingest` and `live_status` path (`store_lock` -> `session`).
        let b2 = barrier.clone();
        let t2 = std::thread::spawn(move || {
            b2.wait();
            for i in 0u64..80 {
                let ts = 10_000 + i * 20;
                if i % 2 == 0 {
                    let res = operation_with_runtime(
                        &json!({
                            "action": "live_ingest",
                            "timestamp_ms": ts,
                            "text": format!("RPC {i}"),
                            "duration_ms": 500,
                        }),
                        LiveRuntimeMode::PersistentServer,
                    );
                    assert!(res.is_ok(), "concurrent live_ingest must succeed: {res:?}");
                } else {
                    let res = operation_with_runtime(
                        &json!({
                            "action": "live_status",
                            "timestamp_ms": ts,
                        }),
                        LiveRuntimeMode::PersistentServer,
                    );
                    assert!(res.is_ok(), "concurrent live_status must succeed: {res:?}");
                }
            }
        });

        // Thread 3: recording finish / counter sync (`sync_persisted_counters_if_active`)
        // plus live preview frame burning. Before the fix, `sync_persisted_counters_if_active`
        // also inverted the lock order (`session` -> `store_lock`).
        let b3 = barrier.clone();
        let s3 = session.clone();
        let t3 = std::thread::spawn(move || {
            b3.wait();
            let mut frame = CaptureFrame::from_bgra(160, 96, 0, vec![0u8; 160 * 96 * 4]).unwrap();
            for i in 0u64..80 {
                let pts_ms = 1_000 + i * 20;
                frame.pts_ms = pts_ms;
                let _ = burn_active_live_preview_frame(&mut frame, pts_ms);
                sync_persisted_counters_if_active(&s3);
            }
        });

        t1.join().expect("SEI ingest thread completed");
        t2.join().expect("RPC thread completed");
        t3.join().expect("counter sync thread completed");
        done.store(true, std::sync::atomic::Ordering::Release);
        watchdog.join().expect("watchdog completed cleanly");

        let stopped = operation_with_runtime(
            &json!({ "action": "live_stop", "timestamp_ms": 30_000 }),
            LiveRuntimeMode::PersistentServer,
        )
        .expect("live_stop succeeds after concurrent traffic");
        assert_eq!(stopped["was_active"], json!(true));
        assert!(
            stopped["cue_count"].as_u64().unwrap_or(0) >= 40,
            "all concurrent cues must survive without corruption: {stopped}"
        );
        assert!(!live_session_state_path().exists());
        assert!(!live_session_journal_path().exists());
        assert!(!live_session_meta_path().exists());
    }

    #[test]
    fn persisted_sei_ingest_is_incremental_proportional_and_lossless_across_compaction() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _data = ScopedDataDir::new("incremental-sei");

        let started = operation_with_runtime(
            &json!({
                "action": "live_start",
                "cea_channel": "cc1",
                "burn_in": true,
                "font_size": 14,
                "position": "bottom",
            }),
            LiveRuntimeMode::PersistentServer,
        )
        .expect("live_start succeeds");
        assert_eq!(started["live"]["active"], json!(true));

        // Feed 400 real SEI triplet packets: mix of control/null triplets and
        // periodic pop-on captions so compaction fires multiple times.
        let mut bytes_after_first_half = 0u64;
        for i in 0u64..400 {
            let pts = 1_000 + i * 33;
            let triplets = if i % 40 == 0 {
                cea608_pop_on_triplets(&format!("CUE{:03}", i / 40))
            } else {
                // Valid Field-1 CEA-608 padding/control triplets.
                vec![[0xFC, 0x80, 0x80], [0xFC, 0x80, 0x80]]
            };
            ingest_active_live_sei_triplets(&triplets, pts);
            if i == 199 {
                let s = active_live_session().unwrap();
                bytes_after_first_half = s.lock().unwrap().test_bytes_written;
            }
        }

        let (
            checkpoint_loads,
            checkpoint_writes,
            journal_appends,
            total_bytes_written,
            session_id,
            rev_before_ext,
        ) = {
            let s = active_live_session().unwrap();
            let g = s.lock().unwrap();
            (
                g.test_checkpoint_loads,
                g.test_checkpoint_writes,
                g.test_journal_appends,
                g.test_bytes_written,
                g.session_id,
                g.revision,
            )
        };

        // 1. Zero full checkpoint reloads during all 400 sustained in-process SEI ingests.
        assert_eq!(
            checkpoint_loads, 0,
            "hot persisted SEI ingest must not reload/replay the checkpoint on every packet"
        );
        // 2. Every SEI ingest was an incremental journal append, and geometric
        //    compaction ran multiple times rather than letting the journal grow forever.
        assert_eq!(journal_appends, 400);
        assert!(
            checkpoint_writes >= 2,
            "geometric compaction should compact the journal (writes={checkpoint_writes})"
        );
        // 3. Total bytes written is linear O(N) — second half must be proportional
        //    to first half (old O(N^2) rewrite wrote >3x more in the second half and
        //    megabytes total).
        let bytes_second_half = total_bytes_written.saturating_sub(bytes_after_first_half);
        assert!(
            bytes_second_half <= bytes_after_first_half.saturating_mul(2) + 4096,
            "persisted SEI writes must scale linearly, not quadratically (first={bytes_after_first_half}, second={bytes_second_half})"
        );
        let state_len = std::fs::metadata(live_session_state_path()).unwrap().len();
        let journal_len = std::fs::metadata(live_session_journal_path())
            .unwrap()
            .len();
        assert!(
            state_len + journal_len < 32_768,
            "compacted on-disk footprint must stay proportional to decoded state (state={state_len}, journal={journal_len})"
        );

        // 4. External incremental tail-read: append a new journal record as
        //    another process would, hydrate, and confirm zero checkpoint reload.
        {
            let store = lock_live_session_store().unwrap();
            let ext_record = PersistedJournalRecord {
                session_id,
                revision: rev_before_ext + 1,
                entry: PersistedJournalEntry::LiveCue {
                    start_ms: 20_000,
                    end_ms: 22_000,
                    text: "EXTERNAL TAIL".to_string(),
                },
            };
            append_journal_records_locked(&store, &[ext_record], false).unwrap();
        }
        let hydrated = hydrate_live_session_from_disk().unwrap().unwrap();
        {
            let g = hydrated.lock().unwrap();
            assert_eq!(
                g.test_checkpoint_loads, 0,
                "external journal append must tail-read without full checkpoint reload"
            );
            assert!(
                g.test_journal_tail_reads >= 1,
                "external append must be consumed via incremental tail read"
            );
            let vis = g.visible_at(20_500);
            assert!(
                vis.iter().any(|c| c.text == "EXTERNAL TAIL"),
                "tail-read cue must be immediately visible: {vis:?}"
            );
        }

        // 5. Lossless mid-cue CEA-608 state across automatic geometric compaction
        //    and cold-process reload: send RCL + ENM + "HO" (no EOC yet), feed padding
        //    triplets until geometric compaction rewrites the checkpoint and
        //    truncates the journal, drop the in-memory session to simulate a
        //    fresh process, hydrate purely from the checkpoint, then send "LD" + EOC.
        let writes_before_mid_cue = hydrated.lock().unwrap().test_checkpoint_writes;
        ingest_active_live_sei_triplets(
            &[[0xFC, 0x14, 0x20], [0xFC, 0x14, 0x2E], [0xFC, 0x48, 0x4F]],
            25_000,
        );
        for pad_i in 0u64..200 {
            ingest_active_live_sei_triplets(
                &[[0xFC, 0x80, 0x80], [0xFC, 0x80, 0x80]],
                25_001 + pad_i,
            );
            if hydrated.lock().unwrap().test_checkpoint_writes > writes_before_mid_cue {
                break;
            }
        }
        assert!(
            hydrated.lock().unwrap().test_checkpoint_writes > writes_before_mid_cue,
            "mid-cue padding stream must trigger geometric checkpoint compaction"
        );
        assert_eq!(
            std::fs::metadata(live_session_journal_path())
                .unwrap()
                .len(),
            0,
            "compaction must truncate the journal after writing the checkpoint"
        );
        set_active_live_session(None);
        let reloaded = hydrate_live_session_from_disk().unwrap().unwrap();
        assert_eq!(reloaded.lock().unwrap().test_checkpoint_loads, 1);
        ingest_active_live_sei_triplets(&[[0xFC, 0x4C, 0x44], [0xFC, 0x14, 0x2F]], 25_300);

        let mut bgra = vec![0u8; 160 * 96 * 4];
        {
            let mut g = reloaded.lock().unwrap();
            let vis = g.visible_at(25_400);
            assert!(
                vis.iter().any(|c| c.text == "HOLD"),
                "mid-cue CEA-608 state must survive compaction and cold reload: {vis:?}"
            );
            let report = g.burn_into_bgra(160, 96, &mut bgra, 25_400).unwrap();
            assert!(
                report.glyphs > 0,
                "reloaded live caption must burn glyphs onto BGRA pixels"
            );
        }

        let stopped = operation_with_runtime(
            &json!({ "action": "live_stop", "timestamp_ms": 26_000 }),
            LiveRuntimeMode::PersistentServer,
        )
        .unwrap();
        assert_eq!(stopped["was_active"], json!(true));
        let cues = stopped["cues"].as_array().unwrap();
        assert!(cues.iter().any(|c| c["text"] == json!("CUE000")));
        assert!(cues.iter().any(|c| c["text"] == json!("CUE009")));
        assert!(cues.iter().any(|c| c["text"] == json!("EXTERNAL TAIL")));
        assert!(cues.iter().any(|c| c["text"] == json!("HOLD")));
    }

    #[test]
    fn persisted_live_session_migrates_legacy_ingest_log_snapshot() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _data = ScopedDataDir::new("legacy-migration");

        // Write a pre-journal legacy snapshot containing `ingest_log` and no `decoder_state`.
        let legacy = json!({
            "config": LiveCaptionConfig::default(),
            "source_path": null,
            "ingest_log": [
                {"kind": "cea608", "channel": 1, "payload_hex": "14204f4b", "pts_ms": 1000},
                {"kind": "cea608", "channel": 1, "payload_hex": "142f", "pts_ms": 1030}
            ],
            "last_pts_ms": 1030,
            "frames_processed": 5,
            "frames_burned": 2,
            "glyphs_burned": 12,
            "revision": 3
        });
        std::fs::write(
            live_session_state_path(),
            serde_json::to_vec_pretty(&legacy).unwrap(),
        )
        .unwrap();

        let status = operation_with_runtime(
            &json!({ "action": "live_status", "timestamp_ms": 1100 }),
            LiveRuntimeMode::PersistedCli,
        )
        .expect("legacy snapshot loads cleanly");
        assert_eq!(status["live"]["active"], json!(true));
        assert_eq!(status["live"]["visible"][0]["text"], json!("OK"));
        assert_eq!(status["live"]["frames_processed"], json!(5));
        assert_eq!(status["live"]["frames_burned"], json!(2));
    }

    #[test]
    fn persisted_cea608_cold_reload_preserves_non_displayed_buffer_with_and_without_enm() {
        let _guard = LIVE_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let _data = ScopedDataDir::new("cea608-enm-cold-reload");

        operation_with_runtime(
            &json!({
                "action": "live_start",
                "cea_channel": "cc1",
                "burn_in": true,
            }),
            LiveRuntimeMode::PersistentServer,
        )
        .expect("live_start succeeds");

        // Populate both screens with 6-character cues so non-displayed memory
        // initially holds "CUE008" when "CUE009" is visible.
        ingest_active_live_sei_triplets(&cea608_pop_on_triplets("CUE008"), 1_000);
        ingest_active_live_sei_triplets(&cea608_pop_on_triplets("CUE009"), 2_000);

        // Case A: Standard RCL + ENM + "HO" -> force checkpoint -> cold reload -> "LD" + EOC => "HOLD".
        ingest_active_live_sei_triplets(
            &[[0xFC, 0x14, 0x20], [0xFC, 0x14, 0x2E], [0xFC, 0x48, 0x4F]],
            3_000,
        );
        {
            let store = lock_live_session_store().unwrap();
            let s = active_live_session().unwrap();
            let mut g = s.lock().unwrap();
            let next_seq = g.checkpoint_seq.saturating_add(1);
            let snap = g.build_checkpoint_snapshot(next_seq);
            let (_, bytes) = write_checkpoint_snapshot_locked(&store, &snap, false).unwrap();
            g.checkpoint_seq = next_seq;
            g.checkpoint_bytes = bytes;
            g.journal_offset = 0;
        }
        set_active_live_session(None);
        let reloaded_a = hydrate_live_session_from_disk().unwrap().unwrap();
        ingest_active_live_sei_triplets(&[[0xFC, 0x4C, 0x44], [0xFC, 0x14, 0x2F]], 3_500);
        let vis_a = reloaded_a.lock().unwrap().visible_at(3_600);
        assert!(
            vis_a.iter().any(|c| c.text == "HOLD"),
            "RCL+ENM mid-cue reload must yield exact HOLD without leftover bytes: {vis_a:?}"
        );

        // Case B: Omitting ENM preserves existing non-displayed memory ("CUE009")
        // across checkpoint and cold reload per ANSI/CTA-608-E: "XY" + reload + "ZW" -> "XYZW09".
        ingest_active_live_sei_triplets(&[[0xFC, 0x14, 0x20], [0xFC, 0x58, 0x59]], 4_000);
        {
            let store = lock_live_session_store().unwrap();
            let s = active_live_session().unwrap();
            let mut g = s.lock().unwrap();
            let next_seq = g.checkpoint_seq.saturating_add(1);
            let snap = g.build_checkpoint_snapshot(next_seq);
            let (_, bytes) = write_checkpoint_snapshot_locked(&store, &snap, false).unwrap();
            g.checkpoint_seq = next_seq;
            g.checkpoint_bytes = bytes;
            g.journal_offset = 0;
        }
        set_active_live_session(None);
        let reloaded_b = hydrate_live_session_from_disk().unwrap().unwrap();
        ingest_active_live_sei_triplets(&[[0xFC, 0x5A, 0x57], [0xFC, 0x14, 0x2F]], 4_500);
        let vis_b = reloaded_b.lock().unwrap().visible_at(4_600);
        assert!(
            vis_b.iter().any(|c| c.text == "XYZW09"),
            "omitting ENM must preserve non-displayed memory cells across cold reload: {vis_b:?}"
        );

        let _ = operation_with_runtime(
            &json!({ "action": "live_stop", "timestamp_ms": 5_000 }),
            LiveRuntimeMode::PersistentServer,
        );
    }

    #[test]
    fn burn_mp4_encoder_config_honors_runtime_gop_rate_control_and_quality() {
        use crate::media_pipeline::h264::RateControlMode;

        for requested_gop in [1u32, 3, 12, 60, 240] {
            let opts = BurnVideoOptions {
                gop: Some(requested_gop),
                rate_control: BurnRateControl::Crf,
                quality: Some(24),
                bitrate_kbps: Some(1_500),
                ..BurnVideoOptions::default()
            };
            let (cfg, rc_label, eff_br, eff_q, eff_gop) = burn_mp4_encoder_config_with_options(
                320,
                180,
                25,
                &opts,
                50_000,
                25,
                Some(1),
                Some(1),
                1,
                false,
            );
            assert_eq!(eff_gop, requested_gop);
            assert_eq!(cfg.keyframe_interval, requested_gop);
            assert_eq!(cfg.all_intra, requested_gop == 1);
            assert_eq!(rc_label, "crf");
            assert_eq!(cfg.rate_control, RateControlMode::Crf { crf: 24 });
            assert_eq!(cfg.max_bitrate_kbps, Some(1_500));
            assert_eq!(eff_br, Some(1_500));
            assert_eq!(eff_q, Some(24));
        }

        let default_opts = BurnVideoOptions::default();
        let (cfg_default, _, _, _, gop_default) = burn_mp4_encoder_config_with_options(
            320,
            180,
            24,
            &default_opts,
            50_000,
            24,
            None,
            None,
            6,
            false,
        );
        assert_eq!(gop_default, 24);
        assert_eq!(cfg_default.keyframe_interval, 24);
    }

    #[test]
    fn burn_mp4_honors_runtime_gop_keyframe_cadence_on_real_video() {
        use crate::media_pipeline::{
            h264::{H264EncoderConfig, RealH264Encoder},
            mp4, MediaTags,
        };

        let dir =
            std::env::temp_dir().join(format!("caption-burn-in-gop-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let src_mp4 = dir.join("source.mp4");
        let srt = dir.join("captions.srt");
        std::fs::write(&srt, "1\n00:00:00,000 --> 00:00:02,000\nGOP TEST\n\n").unwrap();

        let (w, h, fps) = (64usize, 64usize, 24u32);
        let topo = crate::media_pipeline::active_topology(false);
        let mut enc = RealH264Encoder::with_config(H264EncoderConfig::new(w, h, fps, 400));
        let mut writer = mp4::Mp4Writer::create_exclusive(
            &src_mp4,
            w as u32,
            h as u32,
            fps,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_config(enc.avcc_record());
        let y = vec![32u8; w * h];
        let u = vec![128u8; (w / 2) * (h / 2)];
        let v = vec![128u8; (w / 2) * (h / 2)];
        for idx in 0..7usize {
            let (coded, _) = enc
                .try_encode_yuv420p(&topo, &y, &u, &v, (idx as u64) * 41_666, idx == 0)
                .unwrap();
            writer
                .write_video_sample(&coded.avcc_sample, coded.keyframe)
                .unwrap();
        }
        writer.finish().unwrap();

        let out_gop3 = dir.join("burned_gop3.mp4");
        let resp3 = operation_with_runtime(
            &json!({
                "action": "burn",
                "source": srt.display().to_string(),
                "video": src_mp4.display().to_string(),
                "output": out_gop3.display().to_string(),
                "gop": 3,
                "rate_control": "cqp",
                "quality": 22,
            }),
            LiveRuntimeMode::InProcess,
        )
        .expect("burn with gop=3 succeeds");
        assert_eq!(resp3["gop"], json!(3));
        assert_eq!(resp3["codec"], json!("h264"));
        assert_eq!(resp3["rate_control"], json!("cqp"));
        assert_eq!(resp3["quality"], json!(22));
        let tracks3 = mp4::read_tracks(&out_gop3).unwrap();
        let v3 = tracks3.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(v3.sizes.len(), 7);
        assert_eq!(
            v3.sync_samples,
            vec![1, 4, 7],
            "gop=3 must place keyframes on frames 1, 4, 7"
        );

        let out_gop1 = dir.join("burned_gop1.mp4");
        let resp1 = operation_with_runtime(
            &json!({
                "action": "burn",
                "source": srt.display().to_string(),
                "video": src_mp4.display().to_string(),
                "output": out_gop1.display().to_string(),
                "gop": 1,
            }),
            LiveRuntimeMode::InProcess,
        )
        .expect("burn with gop=1 succeeds");
        assert_eq!(resp1["gop"], json!(1));
        let tracks1 = mp4::read_tracks(&out_gop1).unwrap();
        let v1 = tracks1.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(
            v1.sync_samples,
            vec![1, 2, 3, 4, 5, 6, 7],
            "gop=1 must make every frame a keyframe"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn burn_mp4_preserves_10bit_hevc_precision_end_to_end() {
        use crate::legacy_footage::hevc::{decode_hvcc_precision, HevcPrecisionIntraEncoder};
        use crate::media_pipeline::{h264::RateControlMode, mp4, MediaTags};
        use disc_library::time_remap::{ChromaSubsampling, ColorMetadata, YuvPicture};

        let dir = std::env::temp_dir().join(format!(
            "caption-burn-in-hevc10-test-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let src_mp4 = dir.join("source_hevc10.mp4");
        let srt = dir.join("captions.srt");
        std::fs::write(&srt, "1\n00:00:00,000 --> 00:00:02,000\nHI\n\n").unwrap();

        // Build a real 10-bit Main 10 HEVC MP4 where the top half carries four
        // adjacent 10-bit luma values (512, 513, 514, 515) that all collapse to
        // a single 8-bit value (128) if truncated to 8-bit.
        let (w, h, fps) = (64usize, 64usize, 24u32);
        let mut y = vec![64u16; w * h];
        for row in 0..16 {
            for col in 0..w {
                y[row * w + col] = 512 + (col as u16 % 4);
            }
        }
        let cb = vec![512u16; (w / 2) * (h / 2)];
        let cr = vec![512u16; (w / 2) * (h / 2)];
        let pic = YuvPicture::new(
            w as u32,
            h as u32,
            10,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt709(),
            y.clone(),
            cb,
            cr,
            None,
        )
        .unwrap();

        let mut hevc_enc = HevcPrecisionIntraEncoder::with_rate_control(
            w,
            h,
            (fps, 1),
            10,
            ChromaSubsampling::Yuv420,
            ColorMetadata::bt709(),
            4_000,
            None,
            RateControlMode::Lossless,
        )
        .unwrap();
        let (sample0, _) = hevc_enc.encode_idr_hvcc_rc(&pic).unwrap();
        let (sample1, _) = hevc_enc.encode_idr_hvcc_rc(&pic).unwrap();

        let mut writer = mp4::Mp4Writer::create_exclusive(
            &src_mp4,
            w as u32,
            h as u32,
            fps,
            &MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"hvc1", *b"hvcC", hevc_enc.hvcc());
        writer.set_color_info(1, 1, 1, false);
        writer.write_video_sample(&sample0, true).unwrap();
        writer.write_video_sample(&sample1, true).unwrap();
        writer.finish().unwrap();

        let out_mp4 = dir.join("burned_hevc10.mp4");
        let resp = operation_with_runtime(
            &json!({
                "action": "burn",
                "source": srt.display().to_string(),
                "video": src_mp4.display().to_string(),
                "output": out_mp4.display().to_string(),
                "font_size": 7,
                "position": "bottom",
                "fill_color": "#FFFFFF",
            }),
            LiveRuntimeMode::InProcess,
        )
        .expect("10-bit HEVC MP4 caption burn succeeds");

        assert_eq!(resp["codec"], json!("hevc"));
        assert_eq!(resp["source_bit_depth"], json!(10));
        assert_eq!(resp["bit_depth"], json!(10));

        // Verify output MP4 carries a genuine 10-bit hvc1/hvcC track.
        let out_tracks = mp4::read_tracks(&out_mp4).unwrap();
        let out_video = out_tracks.iter().find(|t| t.is_video()).unwrap();
        assert_eq!(out_video.codec, "hvc1");
        let hvcc_cfg = crate::hevc_av1::parse_hvcc(&out_video.avcc_record).unwrap();
        assert_eq!(hvcc_cfg.bit_depth_luma, 10);
        assert_eq!(hvcc_cfg.bit_depth_chroma, 10);

        let mut file = std::fs::File::open(&out_mp4).unwrap();
        let out_sample0 = mp4::read_sample(&mut file, out_video, 0).unwrap();
        let (_, _, decoded) =
            decode_hvcc_precision(&out_video.avcc_record, &[out_sample0]).unwrap();
        assert_eq!(decoded.len(), 1);
        assert_eq!(decoded[0].bit_depth, 10);

        // Top untouched band must preserve all 4 distinct 10-bit luma steps bit-exactly.
        for col in 0..w {
            assert_eq!(
                decoded[0].y[4 * w + col],
                512 + (col as u16 % 4),
                "10-bit HEVC luma sample at col {col} must survive without 8-bit truncation"
            );
        }
        // Bottom caption band must show bright burned-in glyph pixels (> 800 in 10-bit).
        let bright_caption_pixels = decoded[0].y[(h - 12) * w..]
            .iter()
            .filter(|&&v| v > 800)
            .count();
        assert!(
            bright_caption_pixels > 10,
            "bottom caption region must contain burned-in 10-bit white glyph pixels (got {bright_caption_pixels})"
        );

        // Confirm explicit codec=h264 on 10-bit source refuses silent downconversion
        // unless output_depth=8 is explicitly requested.
        let out_refused = dir.join("refused_h264.mp4");
        let err = operation_with_runtime(
            &json!({
                "action": "burn",
                "source": srt.display().to_string(),
                "video": src_mp4.display().to_string(),
                "output": out_refused.display().to_string(),
                "codec": "h264",
            }),
            LiveRuntimeMode::InProcess,
        )
        .expect_err("explicit h264 on 10-bit source must refuse silent narrowing");
        assert!(
            err.contains("8-bit") && err.contains("hevc"),
            "refusal should explain precision options: {err}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
