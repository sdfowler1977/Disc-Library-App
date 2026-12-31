//! Teleprompter overlay: a script of text that scrolls up over a picture.
//!
//! The module owns one feature end to end. It lays a script out into lines,
//! scrolls the lines past a fixed reading line at a configurable speed, and
//! composites the result over a decoded picture. The overlay can be burned
//! into a new video that keeps the original audio, timing and resolution, or
//! previewed as a still picture, or driven as a live session that can be
//! started, paused, resumed and restarted. The UI pulls frames on its display
//! clock. Headless controls publish a transparent PNG of the current frame.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::fs::{self, File};
use std::io::Write;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use crate::media_pipeline::{compute::ComputeTopology, h264, hevc::HevcPrecisionIntraEncoder, mp4};
use crate::motion_graphics::{self as lettering, Font, Glyph, GlyphCoverage};

type R<T> = Result<T, String>;

/// Name the operation is published under.
pub const OPERATION: &str = "teleprompter_overlay";

/// Every action the operation answers to.
pub const ACTIONS: &[&str] = &[
    "report", "preview", "render", "start", "pause", "resume", "restart", "status", "stop",
];

/// Text alignments the script can use.
pub const ALIGNMENTS: &[&str] = &["left", "center", "right"];

/// Default script speed in lines per second.
pub const DEFAULT_SPEED: f64 = 1.0;
/// Default glyph scale of the built-in script font.
pub const DEFAULT_FONT_SIZE: u32 = 6;
/// Default distance between baselines, as a multiple of the glyph height.
pub const DEFAULT_LINE_SPACING: f32 = 1.25;
/// Default picture size used when a preview has no source to measure.
pub const DEFAULT_PICTURE_WIDTH: u32 = 1920;
/// Default picture height used when a preview has no source to measure.
pub const DEFAULT_PICTURE_HEIGHT: u32 = 1080;
pub const DEFAULT_BITRATE_KBPS: u32 = 8_000;
const DEFAULT_FPS: u32 = 30;

/// Directory under the data home that holds the live sessions.
const SESSION_DIR: &str = "teleprompter-sessions";

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoCodec {
    #[default]
    H264,
    Hevc,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Container {
    #[default]
    Mp4,
    Mov,
}

/// One request field's value, kept as plain data so the same configuration
/// serves the CLI, the served RPC and the native UI.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct OverlayConfig {
    /// Script text, already read from `script` when a script file is given.
    pub text: String,
    /// Glyph scale of the built-in script font.
    pub font_size: u32,
    /// Distance between baselines as a multiple of the glyph height.
    pub line_spacing: f32,
    /// Scroll speed in lines per second.
    pub speed: f64,
    /// Script colour as red, green and blue.
    pub text_color: [u8; 3],
    /// Prompter band colour as red, green and blue.
    pub background_color: [u8; 3],
    /// Script opacity between zero and one.
    pub text_opacity: f32,
    /// Prompter band opacity between zero and one.
    pub background_opacity: f32,
    /// Left margin in pixels.
    pub margin_left: u32,
    /// Right margin in pixels.
    pub margin_right: u32,
    /// Top margin in pixels.
    pub margin_top: u32,
    /// Bottom margin in pixels.
    pub margin_bottom: u32,
    /// Horizontal alignment of the script inside the prompter area.
    pub alignment: String,
    /// Mirror the script horizontally, as a beam-splitter prompter does.
    pub mirror: bool,
    /// Delay before the script starts moving.
    pub start_delay_ms: u64,
    /// Restart the script when the last line reaches the reading line.
    pub loop_script: bool,
    /// Zero selects source timing for video and the display default for live use.
    #[serde(default)]
    pub fps: u32,
    #[serde(default = "default_denominator")]
    pub fps_den: u32,
    #[serde(default = "default_bitrate")]
    pub bitrate_kbps: u32,
    #[serde(default)]
    pub codec: VideoCodec,
    #[serde(default)]
    pub container: Container,
}

fn default_denominator() -> u32 {
    1
}

fn default_bitrate() -> u32 {
    DEFAULT_BITRATE_KBPS
}

impl Default for OverlayConfig {
    fn default() -> Self {
        Self {
            text: String::new(),
            font_size: DEFAULT_FONT_SIZE,
            line_spacing: DEFAULT_LINE_SPACING,
            speed: DEFAULT_SPEED,
            text_color: [255, 255, 255],
            background_color: [0, 0, 0],
            text_opacity: 1.0,
            background_opacity: 0.55,
            margin_left: 48,
            margin_right: 48,
            margin_top: 48,
            margin_bottom: 48,
            alignment: "center".to_owned(),
            mirror: false,
            start_delay_ms: 0,
            loop_script: false,
            fps: 0,
            fps_den: 1,
            bitrate_kbps: DEFAULT_BITRATE_KBPS,
            codec: VideoCodec::default(),
            container: Container::default(),
        }
    }
}

impl OverlayConfig {
    /// Report the configuration as plain JSON for the settings registry and the
    /// native UI.
    pub fn to_json(&self) -> Value {
        json!({
            "text": self.text,
            "font_size": self.font_size,
            "line_spacing": self.line_spacing,
            "speed": self.speed,
            "text_color": color_text(self.text_color),
            "background_color": color_text(self.background_color),
            "text_opacity": self.text_opacity,
            "background_opacity": self.background_opacity,
            "margin_left": self.margin_left,
            "margin_right": self.margin_right,
            "margin_top": self.margin_top,
            "margin_bottom": self.margin_bottom,
            "alignment": self.alignment,
            "mirror": self.mirror,
            "start_delay_ms": self.start_delay_ms,
            "loop_script": self.loop_script,
            "fps": self.fps,
            "fps_den": self.fps_den,
            "bitrate_kbps": self.bitrate_kbps,
            "codec": self.codec,
            "container": self.container,
        })
    }
}

/// Write a colour as the `#RRGGBB` text the request fields take.
fn color_text(color: [u8; 3]) -> String {
    format!("#{:02X}{:02X}{:02X}", color[0], color[1], color[2])
}

/// The laid out script: the wrapped lines and the metrics they were laid out
/// with.
#[derive(Clone, Debug)]
pub struct Layout {
    /// Wrapped script lines.
    pub lines: Vec<String>,
    /// Distance between baselines in pixels.
    pub line_height: u32,
    /// Glyph cell width in pixels.
    pub cell_width: u32,
    /// Glyph cell height in pixels.
    pub cell_height: u32,
    /// Width of the prompter area in pixels.
    pub usable_width: u32,
    /// Height of the prompter area in pixels.
    pub visible_height: u32,
    /// Left edge of the prompter area in pixels.
    pub origin_x: u32,
    /// Top edge of the prompter area in pixels.
    pub origin_y: u32,
}

impl Layout {
    /// Top of the reading line: the fixed line the operator reads from and the
    /// line the script arrives at from below.
    fn reading_y(&self) -> i64 {
        i64::from(self.origin_y) + i64::from(self.visible_height.saturating_sub(self.line_height))
    }

    /// Distance the script has travelled, in pixels, at `elapsed_ms`.
    fn scroll_pixels(&self, config: &OverlayConfig, elapsed_ms: u64) -> f64 {
        if elapsed_ms < config.start_delay_ms {
            return 0.0;
        }
        let seconds = (elapsed_ms - config.start_delay_ms) as f64 / 1000.0;
        let travel = seconds * config.speed * f64::from(self.line_height);
        let lines = self.lines.len();
        if config.loop_script && lines > 1 {
            let period = f64::from(self.line_height) * (lines - 1) as f64;
            if period > 0.0 {
                return travel % period;
            }
        }
        travel
    }
}

/// The colour space the source picture is coded in, so the overlay colours
/// land in the same space as the picture they sit on.
#[derive(Clone, Copy, Debug)]
pub struct ColorSpace {
    /// Matrix coefficients: 1 for BT.709, 5 or 6 for BT.601, 9 for BT.2020 NCL.
    pub matrix: u16,
    /// True when the picture uses the full zero to 255 range.
    pub full_range: bool,
}

impl Default for ColorSpace {
    fn default() -> Self {
        Self {
            matrix: 1,
            full_range: false,
        }
    }
}

impl ColorSpace {
    /// Resolve the colour space from a source track, falling back to the
    /// customary choice for the picture size.
    ///
    /// Reference values:
    /// - ITU-T H.273 / ISO/IEC 23091-2 Table 4 `MatrixCoefficients`: `1` = BT.709,
    ///   `5` = BT.470BG, `6` = SMPTE 170M (BT.601), `9` = BT.2020 NCL.
    /// - SMPTE ST 296 / ITU-R BT.709-6 HD minimum active picture width `1280` px
    ///   (1280×720 HD -> BT.709; `< 1280` SD -> BT.601).
    pub fn from_track(matrix: Option<u8>, full_range: Option<bool>, width: u32) -> Self {
        let matrix = matrix
            .map(u16::from)
            .filter(|value| matches!(*value, 1 | 5 | 6 | 9))
            .unwrap_or_else(|| if width >= 1280 { 1 } else { 6 });
        Self {
            matrix,
            full_range: full_range.unwrap_or(false),
        }
    }

    /// Luma weights `(Kr, Kb)` for the active H.273 matrix coefficients.
    ///
    /// Reference values:
    /// - ITU-R BT.601-7 / SMPTE 170M: `Kr = 0.299`, `Kb = 0.114`.
    /// - ITU-R BT.2020-2 (NCL): `Kr = 0.2627`, `Kb = 0.0593`.
    /// - ITU-R BT.709-6: `Kr = 0.2126`, `Kb = 0.0722`.
    fn luma_weights(&self) -> (f64, f64) {
        match self.matrix {
            5 | 6 => (0.299, 0.114), // BT.601 / SMPTE 170M
            9 => (0.2627, 0.0593),   // BT.2020 NCL
            _ => (0.2126, 0.0722),   // BT.709
        }
    }

    /// Convert an eight bit red, green and blue triple into luma and chroma.
    ///
    /// Reference values (ITU-T H.273 §8.3, 8-bit sample depth):
    /// - Full range: `0..=255` (`u8::MIN..=u8::MAX`).
    /// - Video/narrow range: luma `16..=235` (span `219`), chroma `16..=240`
    ///   centred at `128` (span `224`).
    pub fn rgb_to_yuv(&self, rgb: [u8; 3]) -> (f32, f32, f32) {
        let (kr, kb) = self.luma_weights();
        let kg = 1.0 - kr - kb;
        let r = f64::from(rgb[0]) / 255.0;
        let g = f64::from(rgb[1]) / 255.0;
        let b = f64::from(rgb[2]) / 255.0;
        let y_norm = kr * r + kg * g + kb * b;
        let cb = (b - y_norm) / (2.0 * (1.0 - kb));
        let cr = (r - y_norm) / (2.0 * (1.0 - kr));
        let (y_min, y_span, c_span) = if self.full_range {
            (0.0, 255.0, 255.0)
        } else {
            (16.0, 219.0, 224.0)
        };
        // ITU-T H.273 §8.3 8-bit unsigned code range [0, 255] (u8::MIN..=u8::MAX).
        let y = (y_min + y_span * y_norm).clamp(0.0, 255.0);
        let u = (128.0 + c_span * cb).clamp(0.0, 255.0);
        let v = (128.0 + c_span * cr).clamp(0.0, 255.0);
        (y as f32, u as f32, v as f32)
    }

    /// Convert luma and chroma back into an eight bit red, green and blue
    /// triple.
    pub fn yuv_to_rgb(&self, y: f32, u: f32, v: f32) -> [u8; 3] {
        let (kr, kb) = self.luma_weights();
        let kg = 1.0 - kr - kb;
        let (y_min, y_span, c_span) = if self.full_range {
            (0.0, 255.0, 255.0)
        } else {
            (16.0, 219.0, 224.0)
        };
        let yn = (f64::from(y) - y_min) / y_span;
        let cb = (f64::from(u) - 128.0) / c_span;
        let cr = (f64::from(v) - 128.0) / c_span;
        let r = yn + 2.0 * (1.0 - kr) * cr;
        let b = yn + 2.0 * (1.0 - kb) * cb;
        let g = (yn - kr * r - kb * b) / kg;
        // ITU-T H.273 §8.3 8-bit RGB channel code range [0, 255] (u8::MIN..=u8::MAX).
        let clamp = |value: f64| (value * 255.0).round().clamp(0.0, 255.0) as u8;
        [clamp(r), clamp(g), clamp(b)]
    }
}

/// A live scrolling session.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Session {
    /// Session name.
    pub id: String,
    /// The configuration the session scrolls with.
    pub config: OverlayConfig,
    #[serde(default = "default_width")]
    pub width: u32,
    #[serde(default = "default_height")]
    pub height: u32,
    /// One of `running`, `paused` or `stopped`.
    pub state: String,
    /// Milliseconds the script has been scrolling for.
    pub elapsed_ms: u64,
    /// Wall clock milliseconds when the current run segment began.
    pub started_at_ms: u64,
    /// Wall clock milliseconds when the session was last written.
    pub updated_at_ms: u64,
}

fn default_width() -> u32 {
    DEFAULT_PICTURE_WIDTH
}

fn default_height() -> u32 {
    DEFAULT_PICTURE_HEIGHT
}

impl Session {
    /// Milliseconds the script has been scrolling for right now.
    pub fn elapsed_ms(&self, now_ms: u64) -> u64 {
        match self.state.as_str() {
            "running" => self
                .elapsed_ms
                .saturating_add(now_ms.saturating_sub(self.started_at_ms)),
            _ => self.elapsed_ms,
        }
    }

    fn rate(&self) -> (u32, u32) {
        if self.config.fps == 0 {
            (DEFAULT_FPS, 1)
        } else {
            (self.config.fps, self.config.fps_den)
        }
    }
}

/// The directory the live sessions live in.
fn data_home() -> PathBuf {
    match std::env::var_os("DISC_LIBRARY_DATA") {
        Some(value) if !value.is_empty() => PathBuf::from(value),
        _ => match std::env::var_os("XDG_DATA_HOME") {
            Some(value) if !value.is_empty() => PathBuf::from(value),
            _ => PathBuf::from(".").join("disc-library"),
        },
    }
}

/// Directory that holds the live sessions.
fn session_dir() -> PathBuf {
    data_home().join(SESSION_DIR)
}

/// Path of one session file.
fn session_path(id: &str) -> PathBuf {
    session_dir().join(format!("{id}.json"))
}

/// Wall clock milliseconds since the epoch.
fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|elapsed| elapsed.as_millis() as u64)
        .unwrap_or(0)
}

/// Refuse a path that escapes the working directory through a parent link.
fn reject_traversal(path: &Path) -> R<()> {
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Err("Paths must not contain '..'".into());
        }
    }
    Ok(())
}

/// Read a text field from the request.
fn text_field(input: &Value, key: &str) -> R<Option<String>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => Ok(Some(text.clone())),
        Some(other) => Err(format!("{key} must be text, not {}", kind_of(other))),
    }
}

/// Read a path field from the request.
fn path_field(input: &Value, key: &str) -> R<Option<PathBuf>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            let trimmed = text.trim();
            if trimmed.is_empty() {
                return Err(format!("{key} must not be empty"));
            }
            let path = PathBuf::from(trimmed);
            reject_traversal(&path)?;
            Ok(Some(path))
        }
        Some(other) => Err(format!("{key} must be a path, not {}", kind_of(other))),
    }
}

/// Read a whole number field from the request.
fn uint_field(input: &Value, key: &str) -> R<Option<u64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => {
            if let Some(value) = number.as_u64() {
                Ok(Some(value))
            } else if let Some(value) = number.as_f64() {
                if value.is_finite() && value >= 0.0 && value.fract() == 0.0 {
                    Ok(Some(value as u64))
                } else {
                    Err(format!("{key} must be a whole number"))
                }
            } else {
                Err(format!("{key} must be a whole number"))
            }
        }
        Some(other) => Err(format!(
            "{key} must be a whole number, not {}",
            kind_of(other)
        )),
    }
}

/// Parse a 32-bit unsigned integer field (`0..=u32::MAX` = 4,294,967,295,
/// matching Rust `u32` and ISO/IEC 14496-12 32-bit unsigned box fields).
fn u32_field(input: &Value, key: &str, default: u32) -> R<u32> {
    let value = uint_field(input, key)?.unwrap_or(u64::from(default));
    u32::try_from(value).map_err(|_| format!("{key} exceeds the 32-bit field range"))
}

/// Parse a strictly positive 32-bit unsigned integer field (`1..=u32::MAX`).
fn positive_field(input: &Value, key: &str, default: u32) -> R<u32> {
    let value = u32_field(input, key, default)?;
    if value == 0 {
        return Err(format!("{key} must be positive"));
    }
    Ok(value)
}

fn picture_size(input: &Value) -> R<(u32, u32)> {
    Ok((
        positive_field(input, "width", DEFAULT_PICTURE_WIDTH)?,
        positive_field(input, "height", DEFAULT_PICTURE_HEIGHT)?,
    ))
}

/// Read a fractional number field from the request.
fn number_field(input: &Value, key: &str) -> R<Option<f64>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .filter(|value| value.is_finite())
            .map(Some)
            .ok_or_else(|| format!("{key} must be a number")),
        Some(other) => Err(format!("{key} must be a number, not {}", kind_of(other))),
    }
}

/// Read a boolean field from the request.
fn bool_field(input: &Value, key: &str) -> R<Option<bool>> {
    match input.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(flag)) => Ok(Some(*flag)),
        Some(other) => Err(format!(
            "{key} must be true or false, not {}",
            kind_of(other)
        )),
    }
}

/// Name the JSON kind of a value, for error messages.
fn kind_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "a boolean",
        Value::Number(_) => "a number",
        Value::String(_) => "text",
        Value::Array(_) => "a list",
        Value::Object(_) => "an object",
    }
}

/// Parse a colour written as `#RRGGBB` or `#RRGGBBAA`.
fn parse_color(text: &str) -> R<[u8; 3]> {
    let trimmed = text.trim().trim_start_matches('#');
    if !trimmed.is_ascii() || !matches!(trimmed.len(), 6 | 8) {
        return Err(format!("{text} is not a #RRGGBB colour"));
    }
    let mut value = [0u8; 3];
    for (index, slot) in value.iter_mut().enumerate() {
        let start = index * 2;
        *slot = u8::from_str_radix(&trimmed[start..start + 2], 16)
            .map_err(|_| format!("{text} is not a #RRGGBB colour"))?;
    }
    Ok(value)
}

/// Read the action the request asks for.
fn action_of(input: &Value) -> R<String> {
    let action = text_field(input, "action")?
        .unwrap_or_else(|| "report".to_owned())
        .trim()
        .to_ascii_lowercase();
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "Unknown teleprompter action {action:?}. Use one of {}.",
            ACTIONS.join(", ")
        ));
    }
    Ok(action)
}

fn export_settings(input: &Value, config: &mut OverlayConfig) -> R<()> {
    if let Some(codec) = input.get("codec") {
        config.codec =
            serde_json::from_value(codec.clone()).map_err(|e| format!("Invalid codec: {e}"))?;
    }
    if let Some(container) = input.get("container") {
        config.container = serde_json::from_value(container.clone())
            .map_err(|e| format!("Invalid container: {e}"))?;
    }
    config.bitrate_kbps = positive_field(input, "bitrate_kbps", config.bitrate_kbps)?;
    config.fps = u32_field(input, "fps", config.fps)?;
    config.fps_den = positive_field(input, "fps_den", config.fps_den)?;
    Ok(())
}

/// Build the overlay configuration from a request.
pub fn config_from_request(input: &Value) -> R<OverlayConfig> {
    let mut config = OverlayConfig::default();
    if let Some(text) = text_field(input, "text")? {
        config.text = text;
    }
    if let Some(script) = path_field(input, "script")? {
        let body = std::fs::read_to_string(&script)
            .map_err(|error| format!("Cannot read the script {}: {error}", script.display()))?;
        config.text = body;
    }
    config.font_size = positive_field(input, "font_size", config.font_size)?;
    export_settings(input, &mut config)?;
    if let Some(spacing) = number_field(input, "line_spacing")? {
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err("line_spacing must be a positive number of glyph heights".into());
        }
        config.line_spacing = spacing as f32;
    }
    glyph_heights(&config)?;
    if let Some(speed) = number_field(input, "speed")? {
        if !speed.is_finite() || speed < 0.0 {
            return Err("speed must be a number of lines per second".into());
        }
        config.speed = speed;
    }
    if let Some(text) = text_field(input, "text_color")? {
        config.text_color = parse_color(&text)?;
    }
    if let Some(text) = text_field(input, "background_color")? {
        config.background_color = parse_color(&text)?;
    }
    if let Some(opacity) = number_field(input, "text_opacity")? {
        // Porter-Duff (1984) / ISO/IEC 15948 normalized alpha opacity range [0.0, 1.0].
        if !(0.0..=1.0).contains(&opacity) {
            return Err("text_opacity must be between 0 and 1".into());
        }
        config.text_opacity = opacity as f32;
    }
    if let Some(opacity) = number_field(input, "background_opacity")? {
        // Porter-Duff (1984) / ISO/IEC 15948 normalized alpha opacity range [0.0, 1.0].
        if !(0.0..=1.0).contains(&opacity) {
            return Err("background_opacity must be between 0 and 1".into());
        }
        config.background_opacity = opacity as f32;
    }
    config.margin_left = u32_field(input, "margin_left", config.margin_left)?;
    config.margin_right = u32_field(input, "margin_right", config.margin_right)?;
    config.margin_top = u32_field(input, "margin_top", config.margin_top)?;
    config.margin_bottom = u32_field(input, "margin_bottom", config.margin_bottom)?;
    if let Some(alignment) = text_field(input, "alignment")? {
        let alignment = alignment.trim().to_ascii_lowercase();
        if !ALIGNMENTS.contains(&alignment.as_str()) {
            return Err(format!(
                "Unknown alignment {alignment:?}. Use one of {}.",
                ALIGNMENTS.join(", ")
            ));
        }
        config.alignment = alignment;
    }
    if let Some(mirror) = bool_field(input, "mirror")? {
        config.mirror = mirror;
    }
    if let Some(delay) = uint_field(input, "start_delay_ms")? {
        config.start_delay_ms = delay;
    }
    if let Some(loop_script) = bool_field(input, "loop_script")? {
        config.loop_script = loop_script;
    }
    Ok(config)
}

/// Validate a request and report the action it asks for.
pub fn validate_request(input: &Value) -> R<String> {
    let action = action_of(input)?;
    if matches!(action.as_str(), "report" | "preview" | "render" | "start") {
        glyph_height(positive_field(input, "font_size", DEFAULT_FONT_SIZE)?)?;
    }
    if action == "render" {
        let options = render_options(input)?;
        if !options.source.is_file() {
            return Err(format!(
                "The source {} does not exist",
                options.source.display()
            ));
        }
    }
    if action == "preview" {
        path_field(input, "output")?.ok_or("The teleprompter preview needs an output path")?;
    }
    if matches!(
        action.as_str(),
        "start" | "pause" | "resume" | "restart" | "status" | "stop"
    ) {
        session_name(input)?;
    }
    Ok(action)
}

/// The built-in script font.
fn script_font() -> Option<Font> {
    lettering::FontBook::new().font("default").cloned()
}

/// The glyph one character stands for, falling back to the capital letter when
/// the face carries no lower case shape.
fn glyph_for<'a>(font: &'a Font, character: char) -> Option<&'a Glyph> {
    font.glyphs
        .get(&character)
        .or_else(|| font.glyphs.get(&character.to_ascii_uppercase()))
}

/// Width of one character cell in unscaled font units.
fn cell_advance(font: &Font) -> f64 {
    font.glyphs
        .values()
        .map(|glyph| glyph.advance)
        .fold(0.0f64, f64::max)
}

/// Wrap the script into lines that fit the prompter area.
fn wrap_script(config: &OverlayConfig, font: &Font, usable_width: u32) -> Vec<String> {
    let advance = cell_advance(font);
    let scale = f64::from(config.font_size);
    // Minimum 1 character per line ensures character-level wrapping always makes progress.
    let max_cells = if advance > 0.0 {
        ((f64::from(usable_width) / (advance * scale)).floor() as usize).max(1)
    } else {
        1
    };
    let mut lines: Vec<String> = Vec::new();
    for paragraph in config.text.split('\n') {
        let mut current = String::new();
        for word in paragraph.split_whitespace() {
            let candidate_len = current.chars().count() + usize::from(!current.is_empty());
            if candidate_len + word.chars().count() > max_cells && !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            if !current.is_empty() {
                current.push(' ');
            }
            // A single word longer than the line is broken on character
            // boundaries so it never runs off the prompter area.
            for character in word.chars() {
                if current.chars().count() >= max_cells {
                    lines.push(std::mem::take(&mut current));
                }
                current.push(character);
            }
        }
        lines.push(current);
    }
    while lines.last().is_some_and(|line| line.is_empty()) {
        lines.pop();
    }
    if lines.is_empty() {
        lines.push(String::new());
    }
    lines
}

/// Convert a positive floating-point pixel metric into the 32-bit unsigned
/// pixel range `1..=u32::MAX` (minimum 1 pixel raster unit, maximum `u32::MAX`).
fn metric(pixels: f64, field: &str) -> R<u32> {
    if !pixels.is_finite() || pixels <= 0.0 || pixels.round() > f64::from(u32::MAX) {
        return Err(format!("{field} produces an unrepresentable pixel size"));
    }
    Ok((pixels.round() as u32).max(1))
}

/// Exact native bitmap height of the built-in 5×7 glyph face in
/// `crate::motion_graphics` is 7 rows.
fn glyph_height(font_size: u32) -> R<u32> {
    font_size
        .checked_mul(7)
        .ok_or_else(|| "font_size overflows the seven-row glyph height".into())
}

fn glyph_heights(config: &OverlayConfig) -> R<(u32, u32)> {
    let cell = glyph_height(config.font_size)?;
    let line = metric(
        f64::from(cell) * f64::from(config.line_spacing),
        "font_size or line_spacing",
    )?;
    Ok((cell, line))
}

/// Lay the script out for a picture of the given size.
pub fn layout_for(config: &OverlayConfig, width: u32, height: u32) -> R<Layout> {
    let font = script_font().ok_or("The script font is unavailable")?;
    let usable_width = width
        .saturating_sub(config.margin_left)
        .saturating_sub(config.margin_right);
    let visible_height = height
        .saturating_sub(config.margin_top)
        .saturating_sub(config.margin_bottom);
    if usable_width == 0 || visible_height == 0 {
        return Err(
            "The prompter area is empty. Reduce the margins or use a larger picture.".into(),
        );
    }
    let advance = cell_advance(&font);
    let (cell_height, line_height) = glyph_heights(config)?;
    let cell_width = metric(advance * f64::from(config.font_size), "font_size")?;
    if cell_width > usable_width || cell_height > visible_height {
        return Err(format!(
            "A glyph of {} by {} pixels does not fit the {usable_width} by {visible_height} pixel prompter area. Reduce font_size or the margins.",
            cell_width, cell_height
        ));
    }
    let lines = wrap_script(config, &font, usable_width);
    Ok(Layout {
        lines,
        line_height,
        cell_width,
        cell_height,
        usable_width,
        visible_height,
        origin_x: config.margin_left,
        origin_y: config.margin_top,
    })
}

/// Width of one laid out line in pixels.
fn line_width(line: &str, font: &Font, cell_width: u32) -> u32 {
    let advance = cell_advance(font);
    if advance <= 0.0 {
        return 0;
    }
    let mut cells = 0.0f64;
    for character in line.chars() {
        cells += glyph_for(font, character)
            .map(|glyph| glyph.advance)
            .unwrap_or(advance);
    }
    (cells / advance * f64::from(cell_width)).round() as u32
}

/// Stamp one glyph into a coverage map, scaling the built-in bitmap with area
/// averaging so the script keeps smooth edges at large sizes.
fn stamp_glyph(
    glyph: &Glyph,
    x: i64,
    y: i64,
    cell_width: u32,
    cell_height: u32,
    mirror: bool,
    coverage: &mut [u8],
    picture_width: u32,
    picture_height: u32,
) {
    let GlyphCoverage::Bitmap {
        width: bits,
        height: rows,
        data,
    } = &glyph.coverage
    else {
        return;
    };
    let bits = *bits as u64;
    let rows = *rows as u64;
    if bits == 0 || rows == 0 {
        return;
    }
    for ty in 0..cell_height {
        let py = y + i64::from(ty);
        if py < 0 || py >= i64::from(picture_height) {
            continue;
        }
        // Half-open source texel bounds `[0, rows)` ensuring >= 1 sampled texel and in-bounds indexing.
        let sy0 = (u64::from(ty) * rows / u64::from(cell_height)).min(rows - 1);
        let sy1 = ((u64::from(ty) + 1) * rows / u64::from(cell_height)).clamp(sy0 + 1, rows);
        for tx in 0..cell_width {
            let px = x + i64::from(tx);
            if px < 0 || px >= i64::from(picture_width) {
                continue;
            }
            // Half-open source texel bounds `[0, bits)` ensuring >= 1 sampled texel and in-bounds indexing.
            let sx0 = (u64::from(tx) * bits / u64::from(cell_width)).min(bits - 1);
            let sx1 = ((u64::from(tx) + 1) * bits / u64::from(cell_width)).clamp(sx0 + 1, bits);
            let mut sum = 0.0f64;
            let mut count = 0.0f64;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    let source_x = if mirror { bits - 1 - sx } else { sx };
                    sum += data[source_x as usize + sy as usize * bits as usize];
                    count += 1.0;
                }
            }
            if count <= 0.0 {
                continue;
            }
            // 8-bit unsigned coverage range [0, 255] (u8::MIN..=u8::MAX).
            let value = (sum / count * 255.0).round().clamp(0.0, 255.0) as u8;
            if value == 0 {
                continue;
            }
            let index = py as usize * picture_width as usize + px as usize;
            if value > coverage[index] {
                coverage[index] = value;
            }
        }
    }
}

/// Draw the placeholder box used for characters the built-in font lacks.
#[allow(clippy::too_many_arguments)]
fn draw_missing_glyph(
    x: i64,
    y: i64,
    cell_width: u32,
    cell_height: u32,
    mirror: bool,
    origin_x: i64,
    usable_width: u32,
    coverage: &mut [u8],
    picture_width: u32,
    picture_height: u32,
) {
    let draw_x = if mirror {
        origin_x + i64::from(usable_width) - (x - origin_x) - i64::from(cell_width)
    } else {
        x
    };
    // Minimum 1-pixel raster unit so the placeholder corner marks remain drawable at small cells.
    let inset = i64::from((cell_width / 6).max(1));
    let left = draw_x + inset;
    let right = draw_x + i64::from(cell_width) - inset;
    let top = y + inset;
    let bottom = y + i64::from(cell_height) - inset;
    let arm = i64::from((cell_width / 4).max(1));
    for (px, py) in [(left, top), (right, top), (left, bottom), (right, bottom)] {
        for step in 0..arm {
            for (tx, ty) in [(px + step, py), (px, py + step)] {
                if tx < 0
                    || ty < 0
                    || tx >= i64::from(picture_width)
                    || ty >= i64::from(picture_height)
                {
                    continue;
                }
                let index = ty as usize * picture_width as usize + tx as usize;
                coverage[index] = 255;
            }
        }
    }
}

/// Draw the scrolled script into the coverage maps.
fn draw_script(
    config: &OverlayConfig,
    layout: &Layout,
    font: &Font,
    picture_width: u32,
    picture_height: u32,
    elapsed_ms: u64,
    text_coverage: &mut [u8],
    band_coverage: &mut [u8],
) {
    let scroll = layout.scroll_pixels(config, elapsed_ms).round() as i64;
    let reading_y = layout.reading_y();
    let origin_x = i64::from(layout.origin_x);
    let origin_y = i64::from(layout.origin_y);
    let band_top = origin_y;
    // Clip the prompter band bottom to the frame height `[0, picture_height]` for slice safety.
    let band_bottom = (origin_y + i64::from(layout.visible_height)).min(i64::from(picture_height));
    let row_width = picture_width as usize;
    let text_coverage =
        &mut text_coverage[band_top as usize * row_width..band_bottom as usize * row_width];
    let line_height = i64::from(layout.line_height);
    let advance = cell_advance(font);
    if advance <= 0.0 {
        return;
    }

    // Line `i` sits at `reading_y + i * line_height - scroll` and reaches into
    // the prompter area while its top is above the bottom of the area and its
    // bottom is below the top of it.
    // Once all lines are off screen the elapsed distance can be much
    // larger than a signed pixel coordinate.
    if i128::from(scroll)
        >= i128::from(band_bottom - band_top) + i128::from(line_height) * layout.lines.len() as i128
    {
        return;
    }
    // Restrict line iteration to valid indices `0..layout.lines.len()`.
    let first = (band_top - reading_y + scroll)
        .div_euclid(line_height)
        .max(0);
    let last = -((reading_y - band_bottom - scroll).div_euclid(line_height));
    let last = last.min(layout.lines.len() as i64);

    for index in first..last {
        let Some(line) = layout.lines.get(index as usize) else {
            continue;
        };
        let top = reading_y + index * line_height - scroll;
        let bottom = top + line_height;
        if bottom <= band_top || top >= band_bottom {
            continue;
        }
        // Intersect the line span with the visible prompter band `[band_top, band_bottom)`.
        let band_y0 = top.max(band_top);
        let band_y1 = bottom.min(band_bottom);
        for py in band_y0..band_y1 {
            let start = py as usize * row_width + layout.origin_x as usize;
            band_coverage[start..start + layout.usable_width as usize].fill(255);
        }
        let width = line_width(line, font, layout.cell_width);
        let align_x = match config.alignment.as_str() {
            "left" => origin_x,
            "right" => origin_x + i64::from(layout.usable_width) - i64::from(width),
            _ => origin_x + (i64::from(layout.usable_width) - i64::from(width)) / 2,
        };
        let mut cursor = align_x;
        for character in line.chars() {
            let glyph = glyph_for(font, character);
            let cells = glyph.map(|glyph| glyph.advance).unwrap_or(advance);
            if let Some(glyph) = glyph {
                // The advance includes the gap between letters. Scale only
                // the ink bitmap, leaving that gap open in both orientations.
                let glyph_width = match &glyph.coverage {
                    GlyphCoverage::Bitmap { width, .. } => width
                        .checked_mul(config.font_size)
                        .unwrap_or(layout.cell_width),
                    _ => layout.cell_width,
                };
                let draw_x = if config.mirror {
                    origin_x + i64::from(layout.usable_width)
                        - (cursor - origin_x)
                        - i64::from(glyph_width)
                } else {
                    cursor
                };
                stamp_glyph(
                    glyph,
                    draw_x,
                    top - band_top,
                    glyph_width,
                    layout.cell_height,
                    config.mirror,
                    text_coverage,
                    picture_width,
                    layout.visible_height,
                );
            } else {
                // A character the built-in font does not carry is drawn as a
                // hollow box so the operator can see that something is there.
                draw_missing_glyph(
                    cursor,
                    top - band_top,
                    layout.cell_width,
                    layout.cell_height,
                    config.mirror,
                    origin_x,
                    layout.usable_width,
                    text_coverage,
                    picture_width,
                    layout.visible_height,
                );
            }
            cursor += ((cells / advance) * f64::from(layout.cell_width)).round() as i64;
        }
    }
}

trait YuvSample: Copy + Send {
    fn value(self) -> f32;
    fn quantized(value: f32, maximum: f32) -> Self;
}

impl YuvSample for u8 {
    fn value(self) -> f32 {
        f32::from(self)
    }
    fn quantized(value: f32, maximum: f32) -> Self {
        // ITU-T H.264 §6.2 / H.265 §6.2 unsigned sample range `[0, 2^bit_depth - 1]`.
        value.round().clamp(0.0, maximum) as u8
    }
}

impl YuvSample for u16 {
    fn value(self) -> f32 {
        f32::from(self)
    }
    fn quantized(value: f32, maximum: f32) -> Self {
        // ITU-T H.264 §6.2 / H.265 §6.2 unsigned sample range `[0, 2^bit_depth - 1]`.
        value.round().clamp(0.0, maximum) as u16
    }
}

/// Composite the coverage maps over a decoded picture at its native depth.
#[allow(clippy::too_many_arguments)]
fn composite<T: YuvSample>(
    y_plane: &mut [T],
    u_plane: &mut [T],
    v_plane: &mut [T],
    chroma_step_x: u32,
    chroma_step_y: u32,
    text_coverage: &[u8],
    band_coverage: &[u8],
    picture_width: u32,
    picture_height: u32,
    text_alpha: f32,
    band_alpha: f32,
    space: ColorSpace,
    text_color: [u8; 3],
    band_color: [u8; 3],
    bit_depth: u8,
) {
    if picture_width == 0 || picture_height == 0 {
        return;
    }
    let sample_scale = (1u32 << bit_depth.saturating_sub(8)) as f32;
    // ITU-T H.264 §6.2 / H.265 §6.2: `bit_depth`-bit unsigned code max `2^bit_depth - 1`.
    let sample_max = ((1u32 << bit_depth) - 1) as f32;
    let scale_color = |color| {
        let (y, u, v) = space.rgb_to_yuv(color);
        (y * sample_scale, u * sample_scale, v * sample_scale)
    };
    let (text_y, text_u, text_v) = scale_color(text_color);
    let (band_y, band_u, band_v) = scale_color(band_color);
    let width = picture_width as usize;
    // Plane slice safety bound: never index past `y_plane`.
    let height = (picture_height as usize).min(y_plane.len() / width);

    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            // Porter-Duff (1984) normalized alpha [0.0, 1.0].
            let alpha_band = (band_alpha * f32::from(band_coverage[index]) / 255.0).clamp(0.0, 1.0);
            let alpha_text = (text_alpha * f32::from(text_coverage[index]) / 255.0).clamp(0.0, 1.0);
            if alpha_band <= 0.0 && alpha_text <= 0.0 {
                continue;
            }
            let mut luma = y_plane[index].value();
            luma = luma * (1.0 - alpha_band) + band_y * alpha_band;
            luma = luma * (1.0 - alpha_text) + text_y * alpha_text;
            y_plane[index] = T::quantized(luma, sample_max);
        }
    }

    if u_plane.is_empty() || v_plane.is_empty() {
        return;
    }
    // ITU-T H.264 Table 6-1 / H.265 Table 6-1 non-zero chroma subsampling stride (`>= 1`).
    let chroma_step_x = chroma_step_x.max(1) as usize;
    let chroma_step_y = chroma_step_y.max(1) as usize;
    let chroma_width = width.div_ceil(chroma_step_x);
    let chroma_height = height.div_ceil(chroma_step_y);
    // Plane slice safety bound: never index past `u_plane` or `v_plane`.
    let available_rows = (u_plane.len() / chroma_width).min(v_plane.len() / chroma_width);
    for row in 0..chroma_height.min(available_rows) {
        for column in 0..chroma_width {
            let mut band_sum = 0.0f32;
            let mut text_sum = 0.0f32;
            let mut count = 0.0f32;
            for sub_y in 0..chroma_step_y {
                let ly = row * chroma_step_y + sub_y;
                if ly >= height {
                    continue;
                }
                for sub_x in 0..chroma_step_x {
                    let lx = column * chroma_step_x + sub_x;
                    if lx >= width {
                        continue;
                    }
                    let index = ly * width + lx;
                    band_sum += f32::from(band_coverage[index]);
                    text_sum += f32::from(text_coverage[index]);
                    count += 1.0;
                }
            }
            if count <= 0.0 {
                continue;
            }
            // Porter-Duff (1984) normalized alpha [0.0, 1.0].
            let alpha_band = (band_alpha * band_sum / count / 255.0).clamp(0.0, 1.0);
            let alpha_text = (text_alpha * text_sum / count / 255.0).clamp(0.0, 1.0);
            if alpha_band <= 0.0 && alpha_text <= 0.0 {
                continue;
            }
            let index = row * chroma_width as usize + column;
            let mut u = u_plane[index].value();
            u = u * (1.0 - alpha_band) + band_u * alpha_band;
            u = u * (1.0 - alpha_text) + text_u * alpha_text;
            u_plane[index] = T::quantized(u, sample_max);
            let mut v = v_plane[index].value();
            v = v * (1.0 - alpha_band) + band_v * alpha_band;
            v = v * (1.0 - alpha_text) + text_v * alpha_text;
            v_plane[index] = T::quantized(v, sample_max);
        }
    }
}

/// Lay the script out and hold the coverage maps for a picture.
struct Overlay {
    layout: Layout,
    font: Font,
    text_coverage: Vec<u8>,
    band_coverage: Vec<u8>,
    picture_width: u32,
    picture_height: u32,
    _coverage_memory: crate::memory_budget::BudgetLease,
}

fn zero_bytes(len: usize) -> R<Vec<u8>> {
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(len)
        .map_err(|e| format!("Cannot allocate the teleprompter picture: {e}"))?;
    bytes.resize(len, 0);
    Ok(bytes)
}

fn picture_bytes(width: u32, height: u32, bytes_per_pixel: usize) -> R<usize> {
    (width as usize)
        .checked_mul(height as usize)
        .and_then(|cells| cells.checked_mul(bytes_per_pixel))
        .ok_or_else(|| "Teleprompter picture size overflow".to_owned())
}

impl Overlay {
    fn new(config: &OverlayConfig, picture_width: u32, picture_height: u32, yolo: bool) -> R<Self> {
        let font = script_font().ok_or("The script font is unavailable")?;
        let layout = layout_for(config, picture_width, picture_height)?;
        let bytes = picture_bytes(picture_width, picture_height, 2)?;
        let memory =
            crate::memory_budget::BudgetLease::reserve("teleprompter overlay", bytes as u64, yolo)?;
        Ok(Self {
            layout,
            font,
            text_coverage: zero_bytes(bytes / 2)?,
            band_coverage: zero_bytes(bytes / 2)?,
            picture_width,
            picture_height,
            _coverage_memory: memory,
        })
    }

    fn draw(&mut self, config: &OverlayConfig, elapsed_ms: u64) {
        self.text_coverage.fill(0);
        self.band_coverage.fill(0);
        draw_script(
            config,
            &self.layout,
            &self.font,
            self.picture_width,
            self.picture_height,
            elapsed_ms,
            &mut self.text_coverage,
            &mut self.band_coverage,
        );
    }

    /// Draw the script for `elapsed_ms` and composite it over the picture.
    ///
    /// When `explicit_workers` is true, the caller's requested worker count is
    /// honoured under the shared R16 resource policy (`src/memory_budget.rs`,
    /// [`crate::memory_budget::MemoryPolicy`]) without clamping to the shared
    /// pool's CPU core count (bounded only by the indivisible chroma row count
    /// `rows`).
    #[allow(clippy::too_many_arguments)]
    fn apply<T: YuvSample>(
        &mut self,
        config: &OverlayConfig,
        elapsed_ms: u64,
        y_plane: &mut [T],
        u_plane: &mut [T],
        v_plane: &mut [T],
        chroma_step_x: u32,
        chroma_step_y: u32,
        space: ColorSpace,
        workers: usize,
        explicit_workers: bool,
        bit_depth: u8,
    ) -> R<()> {
        use crate::media_pipeline::compute::{active_pool_threads, parallel_for};
        self.draw(config, elapsed_ms);
        let width = self.picture_width as usize;
        let height = self.picture_height as usize;
        let blend = |start: usize, rows: u32, y: &mut [T], u: &mut [T], v: &mut [T]| {
            composite(
                y,
                u,
                v,
                chroma_step_x,
                chroma_step_y,
                &self.text_coverage[start..],
                &self.band_coverage[start..],
                self.picture_width,
                rows,
                config.text_opacity,
                config.background_opacity,
                space,
                config.text_color,
                config.background_color,
                bit_depth,
            );
        };
        // Bands end on chroma row boundaries so adjacent jobs never share
        // samples (ITU-T H.264 Table 6-1 subsampling stride >= 1).
        let step_x = chroma_step_x.max(1) as usize;
        let step = chroma_step_y.max(1) as usize;
        let chroma_width = width.div_ceil(step_x);
        let rows = height.div_ceil(step);
        let jobs = if explicit_workers {
            // Honour explicit user-requested worker counts under the shared R16
            // resource policy (`src/memory_budget.rs`) without clamping to CPU
            // cores; at most one band per indivisible chroma row.
            workers.min(rows)
        } else {
            active_pool_threads(workers.min(rows))
        };
        if jobs <= 1
            || y_plane.len() != width * height
            || u_plane.is_empty()
            || u_plane.len() != v_plane.len()
            || u_plane.len() != rows * chroma_width
        {
            blend(0, self.picture_height, y_plane, u_plane, v_plane);
            return Ok(());
        }
        let band = rows.div_ceil(jobs);
        let luma = band * step * width;
        let chroma = band * chroma_width;
        if explicit_workers && jobs > active_pool_threads(jobs) {
            let mut slices: Vec<_> = y_plane
                .chunks_mut(luma)
                .zip(u_plane.chunks_mut(chroma))
                .zip(v_plane.chunks_mut(chroma))
                .enumerate()
                .collect();
            let first = slices.remove(0);
            std::thread::scope(|scope| -> R<()> {
                let mut handles = Vec::new();
                handles
                    .try_reserve_exact(slices.len())
                    .map_err(|e| format!("Cannot allocate teleprompter workers: {e}"))?;
                for (index, ((y, u), v)) in slices {
                    let handle = std::thread::Builder::new()
                        .spawn_scoped(scope, move || {
                            blend(index * luma, (y.len() / width) as u32, y, u, v);
                        })
                        .map_err(|e| format!("Cannot start teleprompter worker: {e}"))?;
                    handles.push(handle);
                }
                let (index, ((y, u), v)) = first;
                blend(index * luma, (y.len() / width) as u32, y, u, v);
                for handle in handles {
                    handle
                        .join()
                        .map_err(|_| "Teleprompter worker failed".to_owned())?;
                }
                Ok(())
            })?;
        } else {
            let bands: Vec<_> = y_plane
                .chunks_mut(luma)
                .zip(u_plane.chunks_mut(chroma))
                .zip(v_plane.chunks_mut(chroma))
                .map(std::sync::Mutex::new)
                .collect();
            parallel_for(bands.len(), |index| {
                let mut planes = bands[index].lock().unwrap_or_else(|e| e.into_inner());
                let ((y, u), v) = &mut *planes;
                blend(index * luma, (y.len() / width) as u32, y, u, v);
            });
        }
        Ok(())
    }
}

/// Resolve the compute topology and worker count using the shared R4 multicore
/// CPU baseline (`src/media_pipeline/compute.rs`,
/// [`crate::media_pipeline::compute::ComputeTopology`]) and shared R16 resource
/// policy (`src/memory_budget.rs`, [`crate::memory_budget::MemoryPolicy`]):
/// - Accelerators remain enabled when available (`active_topology(true)`).
/// - `yolo` lifts software memory ceilings (`MemoryPolicy::Yolo`, `u64::MAX`)
///   and without an explicit worker count uses all available host CPU cores.
/// - An explicit non-zero worker count is honoured as requested without
///   clamping to the host core count.
fn resolve_topology(yolo: bool, explicit_workers: Option<u32>) -> (ComputeTopology, usize) {
    let mut topology = crate::media_pipeline::active_topology(true);
    if yolo {
        topology.memory.policy = crate::media_pipeline::types::MemoryPolicy::Yolo;
        topology.memory.resident_ceiling_bytes = u64::MAX;
    }
    let effective_workers = match explicit_workers {
        Some(workers) => {
            let count = workers as usize;
            topology.default_workers = count;
            count
        }
        None => {
            // Shared R4 multicore baseline (`src/media_pipeline/compute.rs`):
            // automatic scheduling uses all discovered host CPU cores (>= 1).
            topology.default_workers.max(1)
        }
    };
    (topology, effective_workers)
}

/// The chroma geometry of a decoded picture: how many luma samples share one
/// chroma sample, worked out from the size of the chroma plane.
///
/// Reference values: ITU-T H.264 Table 6-1 / ITU-T H.265 Table 6-1
/// (`SubWidthC`, `SubHeightC`): 4:2:0 = `(2, 2)`, 4:2:2 = `(2, 1)`, 4:4:4 = `(1, 1)`.
fn chroma_geometry(width: u32, height: u32, chroma_samples: usize) -> (u32, u32) {
    let w = width as usize;
    let h = height as usize;
    if chroma_samples == 0 || w == 0 || h == 0 {
        return (1, 1);
    }
    // 4:2:0 halves both axes (using ceiling dimensions for odd picture sizes),
    // 4:2:2 halves only the width, and 4:4:4 keeps every sample.
    let half_w = w.div_ceil(2);
    let half_h = h.div_ceil(2);
    let samples_420 = half_w.saturating_mul(half_h);
    let samples_422 = half_w.saturating_mul(h);
    if chroma_samples <= samples_420 {
        (2, 2)
    } else if chroma_samples <= samples_422 {
        (2, 1)
    } else {
        (1, 1)
    }
}

/// Report the capabilities and the resolved configuration.
fn report(config: &OverlayConfig) -> R<Value> {
    Ok(json!({
        "operation": OPERATION,
        "actions": ACTIONS,
        "codecs": [VideoCodec::H264, VideoCodec::Hevc],
        "containers": [Container::Mp4, Container::Mov],
        "alignments": ALIGNMENTS,
        "default_picture": {
            "width": DEFAULT_PICTURE_WIDTH,
            "height": DEFAULT_PICTURE_HEIGHT,
        },
        "config": config.to_json(),
    }))
}

/// A picture the prompter can be drawn over.
struct PrompterPicture {
    width: u32,
    height: u32,
    y: Vec<u8>,
    u: Vec<u8>,
    v: Vec<u8>,
    space: ColorSpace,
}

/// Build the neutral checkerboard the prompter is previewed on when no source
/// picture is given.
fn checkerboard(width: u32, height: u32, space: ColorSpace) -> PrompterPicture {
    let cells = (width as usize).saturating_mul(height as usize);
    let chroma_width = width.div_ceil(2) as usize;
    let chroma_height = height.div_ceil(2) as usize;
    let mut y = vec![0u8; cells];
    let mut u = vec![0u8; chroma_width * chroma_height];
    let mut v = vec![0u8; chroma_width * chroma_height];
    for row in 0..height as usize {
        for column in 0..width as usize {
            let index = row * width as usize + column;
            let checker = ((column / 16) + (row / 16)) % 2 == 0;
            let color = if checker {
                [24u8, 24, 28]
            } else {
                [40, 40, 46]
            };
            let (luma, chroma_u, chroma_v) = space.rgb_to_yuv(color);
            // ITU-T H.273 §8.3 8-bit unsigned sample range [0, 255] (u8::MIN..=u8::MAX).
            y[index] = luma.round().clamp(0.0, 255.0) as u8;
            let chroma_index = (row / 2) * chroma_width + (column / 2);
            u[chroma_index] = chroma_u.round().clamp(0.0, 255.0) as u8;
            v[chroma_index] = chroma_v.round().clamp(0.0, 255.0) as u8;
        }
    }
    PrompterPicture {
        width,
        height,
        y,
        u,
        v,
        space,
    }
}

/// Decode the first picture of a source video.
fn first_frame(source: &Path) -> R<PrompterPicture> {
    use crate::media_pipeline::mp4;
    let mut file = std::fs::File::open(source)
        .map_err(|error| format!("Cannot open {}: {error}", source.display()))?;
    let tracks = mp4::read_tracks(source)
        .map_err(|error| format!("Cannot read {}: {error}", source.display()))?;
    let video = tracks
        .iter()
        .find(|track| track.handler == *b"vide")
        .ok_or("The source does not hold a video track")?;
    let space = ColorSpace::from_track(video.matrix_coefficients, video.full_range, video.width);
    let mut captured: Option<(usize, usize, Vec<u8>, Vec<u8>, Vec<u8>)> = None;
    crate::media_pipeline::video_track::stream_ordered_video_frames_from(
        &mut file,
        video,
        0,
        |_index, frame| {
            captured = Some((frame.width, frame.height, frame.y, frame.u, frame.v));
            Ok(false)
        },
    )?;
    let (width, height, y, u, v) =
        captured.ok_or("The source does not hold a decodable picture")?;
    Ok(PrompterPicture {
        width: width as u32,
        height: height as u32,
        y,
        u,
        v,
        space,
    })
}

/// Render a still preview of the prompter.
fn preview(input: &Value, config: &OverlayConfig, session: Option<&Session>) -> R<Value> {
    let output =
        path_field(input, "output")?.ok_or("The teleprompter preview needs an output path")?;
    let source = path_field(input, "source")?;
    let overwrite = bool_field(input, "overwrite")?.unwrap_or(false);
    let yolo = bool_field(input, "yolo")?.unwrap_or(false);
    let workers_req = u32_field(input, "workers", 0)?;
    if output.exists() && !overwrite {
        return Err(format!(
            "The output {} already exists. Pass overwrite to replace it.",
            output.display()
        ));
    }
    if let Some(source) = &source {
        if disc_os_ffi::fs::same_file_identity(source, &output) {
            return Err("The output must be different from the source".into());
        }
    }
    let at_ms = uint_field(input, "at_ms")?
        .unwrap_or_else(|| session.map_or(0, |s| s.elapsed_ms(now_ms())));
    let explicit_workers = (workers_req != 0).then_some(workers_req);
    let (_topology, effective_workers) = resolve_topology(yolo, explicit_workers);
    let _preview_memory;
    let mut picture = match &source {
        Some(source) => {
            if !source.is_file() {
                return Err(format!("The source {} does not exist", source.display()));
            }
            first_frame(source)?
        }
        None => {
            let (width, height) = match session {
                Some(s) => (s.width, s.height),
                None => picture_size(input)?,
            };
            layout_for(config, width, height)?;
            // The background and the converted RGB planes coexist until PNG encoding.
            let bytes = picture_bytes(width, height, 9)?;
            _preview_memory = crate::memory_budget::BudgetLease::reserve(
                "teleprompter preview",
                bytes as u64,
                yolo,
            )?;
            checkerboard(width, height, ColorSpace::default())
        }
    };
    if picture.width == 0 || picture.height == 0 {
        return Err("The preview picture size must be greater than zero".into());
    }
    let space = picture.space;
    let mut overlay = Overlay::new(config, picture.width, picture.height, yolo)?;
    let (chroma_step_x, chroma_step_y) =
        chroma_geometry(picture.width, picture.height, picture.u.len());
    overlay.apply(
        config,
        at_ms,
        &mut picture.y,
        &mut picture.u,
        &mut picture.v,
        chroma_step_x,
        chroma_step_y,
        space,
        effective_workers,
        explicit_workers.is_some(),
        8,
    )?;
    let frame = picture_to_frame(&picture, space, chroma_step_x, chroma_step_y)?;
    let bytes = crate::color_scopes::media::encode_png(&frame)?;
    let written = write_output(&output, &bytes, overwrite)?;
    Ok(json!({
        "operation": OPERATION,
        "action": "preview",
        "output": output.display().to_string(),
        "width": picture.width,
        "height": picture.height,
        "at_ms": at_ms,
        "bytes": written,
    }))
}

/// Convert a composited picture into the colour scopes frame layout.
fn picture_to_frame(
    picture: &PrompterPicture,
    space: ColorSpace,
    chroma_step_x: u32,
    chroma_step_y: u32,
) -> R<crate::color_scopes::Frame> {
    let width = picture.width as usize;
    let height = picture.height as usize;
    if width == 0 || height == 0 {
        return Err("The preview picture size must be greater than zero".into());
    }
    let cells = width.saturating_mul(height);
    // ITU-T H.264 Table 6-1 / H.265 Table 6-1 non-zero chroma subsampling stride (`>= 1`).
    let step_x = chroma_step_x.max(1) as usize;
    let step_y = chroma_step_y.max(1) as usize;
    let chroma_width = width.div_ceil(step_x);
    let mut red = vec![0u16; cells];
    let mut green = vec![0u16; cells];
    let mut blue = vec![0u16; cells];
    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            let (u, v) = if picture.u.is_empty() {
                (128.0, 128.0)
            } else {
                let chroma_index = (row / step_y) * chroma_width + (column / step_x);
                // Slice safety bound: clamp index to `0..len`.
                (
                    f32::from(picture.u[chroma_index.min(picture.u.len() - 1)]),
                    f32::from(picture.v[chroma_index.min(picture.v.len() - 1)]),
                )
            };
            let color = space.yuv_to_rgb(f32::from(picture.y[index]), u, v);
            // ISO/IEC 15948 §12.5 8-to-16-bit full-range scaling factor `u16::MAX / u8::MAX = 257`.
            red[index] = u16::from(color[0]) * 257;
            green[index] = u16::from(color[1]) * 257;
            blue[index] = u16::from(color[2]) * 257;
        }
    }
    Ok(crate::color_scopes::Frame {
        width,
        height,
        red,
        green,
        blue,
        depth: 8,
        alpha: None,
        primaries: None,
        transfer: None,
        matrix: None,
    })
}

/// Publish the entire still or session only after the write completes.
fn write_output(path: &Path, bytes: &[u8], overwrite: bool) -> R<u64> {
    let mut stage = Stage::create(path)?;
    stage
        .file
        .write_all(bytes)
        .map_err(|e| format!("Cannot write {}: {e}", path.display()))?;
    stage.sync()?;
    stage.publish(path, overwrite, None)
}

/// The options the render action reads.
struct RenderOptions {
    source: PathBuf,
    output: PathBuf,
    quality: Option<u8>,
    overwrite: bool,
    duration_ms: Option<u64>,
    workers: Option<u32>,
    yolo: bool,
}

/// Read the render options from a request.
fn render_options(input: &Value) -> R<RenderOptions> {
    let source = path_field(input, "source")?
        .ok_or("The teleprompter overlay needs a source video to render over")?;
    let output =
        path_field(input, "output")?.ok_or("The teleprompter overlay needs an output path")?;
    // ITU-T H.264 §7.4.2.2 / ITU-T H.265 §7.4.3.3.1: 8-bit luma QP range is `0..=51`.
    let quality = match uint_field(input, "quality")? {
        Some(value) if value <= 51 => Some(value as u8),
        Some(_) => return Err("quality must be between 0 and 51".into()),
        None => None,
    };
    let workers = u32_field(input, "workers", 0)?;
    let duration_ms = match uint_field(input, "duration_ms")? {
        Some(0) => return Err("duration_ms must be positive".into()),
        other => other,
    };
    Ok(RenderOptions {
        source,
        output,
        quality,
        overwrite: bool_field(input, "overwrite")?.unwrap_or(false),
        duration_ms,
        workers: (workers != 0).then_some(workers),
        yolo: bool_field(input, "yolo")?.unwrap_or(false),
    })
}

/// True once a picture's presentation timestamp reaches or passes `limit_ms`.
fn reached_duration_limit(ticks: u64, clock: u32, limit_ms: u64) -> bool {
    u128::from(ticks).saturating_mul(1000) >= u128::from(limit_ms).saturating_mul(u128::from(clock))
}

/// Count output instants strictly before the end of this source picture.
/// A rate change samples the source timeline without retiming the soundtrack.
fn output_end(ticks: u64, clock: u32, num: u32, den: u32) -> R<u64> {
    let end = (u128::from(ticks) * u128::from(num)).div_ceil(u128::from(clock) * u128::from(den));
    u64::try_from(end).map_err(|_| "The output frame count overflows".into())
}

fn timestamp_us(ticks: u64, clock: u32) -> R<u64> {
    let value = (u128::from(ticks) * 1_000_000 + u128::from(clock / 2)) / u128::from(clock);
    u64::try_from(value).map_err(|_| "The video timestamp overflows".into())
}

/// Count how many leading samples from an audio track fit within a movie
/// duration of `limit_ticks / limit_clock` seconds, accounting for the track's
/// `timescale`, movie-level `start_delay_ms`, and `media_start` priming ticks.
fn trimmed_audio_sample_count(
    sample_durations: &[u32],
    audio_timescale: u32,
    start_delay_ms: u64,
    media_start: u64,
    limit_ticks: u128,
    limit_clock: u32,
) -> usize {
    if sample_durations.is_empty() || audio_timescale == 0 || limit_clock == 0 || limit_ticks == 0 {
        return 0;
    }
    let video_ms_scaled = limit_ticks.saturating_mul(1000);
    let delay_ms_scaled = u128::from(start_delay_ms).saturating_mul(u128::from(limit_clock));
    if delay_ms_scaled >= video_ms_scaled {
        return 0;
    }
    let remaining_ms_scaled = video_ms_scaled - delay_ms_scaled;
    let denom = 1000u128 * u128::from(limit_clock);
    let avail_play_ticks = remaining_ms_scaled.saturating_mul(u128::from(audio_timescale)) / denom;
    let max_media_ticks = u128::from(media_start).saturating_add(avail_play_ticks);
    let mut cursor = 0u128;
    let mut keep = 0usize;
    for &duration in sample_durations {
        let next = cursor.saturating_add(u128::from(duration));
        if next > max_media_ticks {
            break;
        }
        cursor = next;
        keep += 1;
    }
    if cursor <= u128::from(media_start) {
        return 0;
    }
    keep
}

/// The encoder and its working memory live only for the picture pass.
enum Encoder {
    H264(Box<h264::RealH264Encoder>),
    Hevc {
        encoder: Box<HevcPrecisionIntraEncoder>,
        color: crate::time_remap::ColorMetadata,
        bit_depth: u8,
    },
}

impl Encoder {
    fn new(
        video: &mp4::Mp4Track,
        rate: (u32, u32),
        config: &OverlayConfig,
        options: &RenderOptions,
        topology: &ComputeTopology,
        writer: &mut mp4::Mp4Writer,
        bit_depth: u8,
    ) -> R<(Self, crate::memory_budget::BudgetLease)> {
        use crate::memory_budget::BudgetLease;
        use crate::time_remap::{ChromaSubsampling, ColorMetadata};
        let (width, height) = (video.width as usize, video.height as usize);
        let space =
            ColorSpace::from_track(video.matrix_coefficients, video.full_range, video.width);
        let default_transfer = match space.matrix {
            5 | 6 => 6,
            9 => 14,
            _ => 1,
        };
        let primaries = video.color_primaries.map_or(space.matrix, u16::from);
        let transfer = video
            .transfer_characteristics
            .map_or(default_transfer, u16::from);
        let matrix = video.matrix_coefficients.map_or(space.matrix, u16::from);
        writer.set_color_info(primaries, transfer, matrix, space.full_range);
        if let Some(ref icc) = video.color_icc {
            writer.set_color_icc(icc.clone());
        }
        match config.codec {
            VideoCodec::H264 => {
                // ITU-T H.264 Annex A Baseline/Main/High profiles encode 8-bit samples
                // (`bit_depth_luma_minus8 == 0`); > 8-bit sources require HEVC Main 10
                // (ITU-T H.265 Annex A.3.3).
                if bit_depth > 8 {
                    return Err(format!(
                        "H.264 output cannot preserve this {bit_depth}-bit source. Select HEVC to keep the decoded precision."
                    ));
                }
                let mut settings = h264::H264EncoderConfig::new_rational(
                    width,
                    height,
                    rate.0,
                    rate.1,
                    config.bitrate_kbps,
                );
                if let Some(crf) = options.quality {
                    settings.rate_control = h264::RateControlMode::Crf { crf };
                    // ITU-T H.264 §7.4.2.2: 8-bit luma QP range is `0..=51`.
                    settings.qp_min = 0;
                    settings.qp_max = 51;
                }
                settings.color_primaries = video.color_primaries;
                settings.transfer_characteristics = video.transfer_characteristics;
                settings.matrix_coefficients = video.matrix_coefficients;
                settings.full_range = space.full_range;
                let bytes = h264::RealH264Encoder::streaming_working_bytes(&settings, topology)?;
                let memory = BudgetLease::reserve("teleprompter encoder", bytes, options.yolo)?;
                let encoder = Box::new(h264::RealH264Encoder::with_config(settings));
                writer.set_video_config(encoder.avcc_record());
                Ok((Self::H264(encoder), memory))
            }
            VideoCodec::Hevc => {
                let color = ColorMetadata {
                    primaries,
                    transfer_characteristics: transfer,
                    matrix_coefficients: matrix,
                    full_range: space.full_range,
                };
                // Three 16-bit 4:2:0 pictures (input, padded, reconstruction),
                // prediction modes, transform scratch and escaped sample buffers.
                let blocks =
                    u64::from(video.width.div_ceil(16)) * u64::from(video.height.div_ceil(16));
                let bytes = blocks
                    .checked_mul(256 * 32)
                    .and_then(|n| n.checked_add(64 * 1024))
                    .ok_or("HEVC workspace size overflow")?;
                let memory = BudgetLease::reserve("teleprompter encoder", bytes, options.yolo)?;
                let mode = options.quality.map_or(h264::RateControlMode::Vbr, |crf| {
                    h264::RateControlMode::Crf { crf }
                });
                let encoder = Box::new(HevcPrecisionIntraEncoder::with_rate_control(
                    width,
                    height,
                    rate,
                    bit_depth,
                    ChromaSubsampling::Yuv420,
                    color,
                    config.bitrate_kbps,
                    None,
                    mode,
                )?);
                writer.set_video_codec(*b"hvc1", *b"hvcC", encoder.hvcc());
                Ok((
                    Self::Hevc {
                        encoder,
                        color,
                        bit_depth,
                    },
                    memory,
                ))
            }
        }
    }

    fn write_picture(
        &mut self,
        writer: &mut mp4::Mp4Writer,
        topology: &ComputeTopology,
        picture: &h264::DecodedYuvFrame,
        pts_us: u64,
        first: bool,
    ) -> R<()> {
        match self {
            Self::H264(encoder) => {
                let (sample, _) = encoder.try_encode_yuv420p(
                    topology, &picture.y, &picture.u, &picture.v, pts_us, first,
                )?;
                writer.write_video_sample(&sample.avcc_sample, sample.keyframe)
            }
            Self::Hevc {
                encoder,
                color,
                bit_depth,
            } => {
                if picture.bit_depth() != *bit_depth {
                    return Err(format!(
                        "The source picture depth changed from {bit_depth} to {} bits during export",
                        picture.bit_depth()
                    ));
                }
                if picture.chroma_format != h264::YuvChromaFormat::Yuv420 {
                    return Err("HEVC teleprompter export requires a decoded 4:2:0 picture".into());
                }
                let (y, u, v) = if *bit_depth > 8 {
                    if !picture.is_high_bit_depth() {
                        return Err(format!(
                            "The decoded {bit_depth}-bit picture has no full-precision planes"
                        ));
                    }
                    (
                        picture.y16.clone(),
                        picture.u16_plane.clone(),
                        picture.v16_plane.clone(),
                    )
                } else {
                    (
                        picture.y.iter().copied().map(u16::from).collect(),
                        picture.u.iter().copied().map(u16::from).collect(),
                        picture.v.iter().copied().map(u16::from).collect(),
                    )
                };
                let yuv = crate::time_remap::YuvPicture::new(
                    picture.width as u32,
                    picture.height as u32,
                    *bit_depth,
                    crate::time_remap::ChromaSubsampling::Yuv420,
                    *color,
                    y,
                    u,
                    v,
                    None,
                )
                .map_err(|error| {
                    format!("Cannot construct the precision-preserving HEVC picture: {error}")
                })?;
                let (sample, _) = encoder.encode_idr_hvcc_rc(&yuv)?;
                writer.write_video_sample(&sample, true)
            }
        }
    }
}

fn check_cancelled(cancel: Option<&AtomicBool>) -> R<()> {
    if cancel.is_some_and(|flag| flag.load(Ordering::Acquire))
        || disc_os_ffi::fs::shutdown_requested()
    {
        return Err("Teleprompter render cancelled".into());
    }
    Ok(())
}

/// A named session supplies the script and initial playhead. File export
/// advances on media time, independently of how fast the encoder runs.
fn render(
    input: &Value,
    config: &OverlayConfig,
    session: Option<&Session>,
    cancel: Option<&AtomicBool>,
) -> R<Value> {
    use crate::media_pipeline::video_track;
    use crate::memory_budget::AccountedVec;
    use disc_library::content_fingerprint::content_digest_with_check;

    let check = || check_cancelled(cancel);
    let options = render_options(input)?;
    if !options.source.is_file() {
        return Err(format!(
            "The source {} does not exist",
            options.source.display()
        ));
    }
    if options.output.exists() && !options.overwrite {
        return Err(format!(
            "The output {} already exists. Pass overwrite to replace it.",
            options.output.display()
        ));
    }
    if disc_os_ffi::fs::same_file_identity(&options.source, &options.output) {
        return Err("The output must be different from the source".into());
    }
    let source_size = || {
        fs::metadata(&options.source)
            .map(|meta| meta.len())
            .map_err(|e| {
                format!(
                    "Cannot measure the source {}: {e}",
                    options.source.display()
                )
            })
    };
    let source_bytes = source_size()?;
    let digest = content_digest_with_check(&options.source, check)?;
    let mut file = File::open(&options.source)
        .map_err(|e| format!("Cannot open {}: {e}", options.source.display()))?;
    let header = mp4::top_level_box_budgeted(&options.source, b"moov", options.yolo)?;
    let tables = mp4::tracks_from_header_budgeted(header.as_slice(), options.yolo)?;
    let tracks = tables.tracks();
    let video = tracks
        .iter()
        .find(|track| track.handler == *b"vide")
        .ok_or("The source does not hold a video track")?;
    let width = video.width;
    let height = video.height;
    if width == 0 || height == 0 {
        return Err("The source picture size is unknown".into());
    }
    let mut overlay = Overlay::new(config, width, height, options.yolo)?;
    let timeline = if video.timescale > 0 && video.duration_ticks > 0 {
        Some(video.presentation_timeline()?)
    } else {
        None
    };
    let source_rate = timeline
        .as_ref()
        .and_then(|t| t.samples.iter().find(|sample| sample.duration > 0))
        .map(|sample| u32::try_from(sample.duration).map(|delta| (video.timescale, delta)))
        .transpose()
        .map_err(|_| "Source frame duration exceeds MP4 clock precision")?
        .unwrap_or((DEFAULT_FPS, 1));
    let (clock, delta) = if config.fps == 0 {
        source_rate
    } else {
        if let Some(timing) = &timeline {
            let frames = output_end(
                timing.duration_ticks,
                video.timescale,
                config.fps,
                config.fps_den,
            )?;
            // ISO/IEC 14496-12 §8.7.3.2 (`stsz`) / §8.6.1.2 (`stts`): 32-bit `sample_count` max `u32::MAX`.
            if options.duration_ms.is_none() && frames > u64::from(u32::MAX) {
                return Err(
                    "The selected fps exceeds the MP4 sample count for this duration".into(),
                );
            }
        }
        (config.fps, config.fps_den)
    };
    let space = ColorSpace::from_track(video.matrix_coefficients, video.full_range, width);
    let (fps_num, fps_den) = h264::normalize_frame_rate(clock, delta);
    let (topology, effective_workers) = resolve_topology(options.yolo, options.workers);
    check()?;
    let stage = Stage::create(&options.output)?;
    let mut writer = mp4::Mp4Writer::create_with_file(
        &stage.path,
        stage
            .file
            .try_clone()
            .map_err(|e| format!("Cannot open the staged output: {e}"))?,
        width,
        height,
        h264::rounded_fps(clock, delta),
        &crate::media_pipeline::types::MediaTags::default(),
        &[],
    )?;
    writer.set_yolo(options.yolo)?;
    writer.set_brand(match config.container {
        Container::Mp4 => mp4::Mp4Brand::Isom,
        Container::Mov => mp4::Mp4Brand::QuickTime,
    });
    writer.set_picture_rate(clock, delta)?;
    let source_audio = mp4::extract_source_audio(header.as_slice(), tracks, options.yolo)?;
    drop(header);
    let mut encoder: Option<(Encoder, crate::memory_budget::BudgetLease)> = None;

    let start_ms = session.map_or(0, |s| s.elapsed_ms(now_ms()));
    let paused = session.is_some_and(|s| s.state == "paused");
    let mut durations = AccountedVec::new("teleprompter durations", options.yolo);
    let mut frames = 0u64;
    let mut truncated = false;
    let limit = options.duration_ms;
    video_track::stream_ordered_video_frames_from(&mut file, video, 0, |index, mut frame| {
        check()?;
        let source_time = timeline
            .as_ref()
            .map(|t| {
                t.samples
                    .get(index)
                    .ok_or("Decoded picture is missing its source timestamp")
            })
            .transpose()?;
        let end = match source_time {
            Some(time) if config.fps != 0 => output_end(
                time.pts
                    .checked_add(time.duration)
                    .ok_or("Source timestamp overflow")?,
                video.timescale,
                clock,
                delta,
            )?,
            _ => frames + 1,
        };
        let (chroma_step_x, chroma_step_y) =
            chroma_geometry(frame.width as u32, frame.height as u32, frame.u.len());
        while frames < end {
            check()?;
            let ticks = match source_time {
                Some(time) if config.fps == 0 => time.pts,
                _ => frames
                    .checked_mul(u64::from(delta))
                    .ok_or("Output timestamp overflow")?,
            };
            let pts_us = timestamp_us(ticks, clock)?;
            let elapsed_ms = (pts_us.saturating_add(500)) / 1000;
            if limit.is_some_and(|limit| reached_duration_limit(ticks, clock, limit)) {
                truncated = true;
                return Ok(false);
            }
            // ISO/IEC 14496-12 §8.7.3.2 (`stsz`): 32-bit `sample_count` max `u32::MAX`.
            if frames >= u64::from(u32::MAX) {
                return Err("The picture count exceeds the MP4 sample table".into());
            }
            if let Some(time) = source_time.filter(|_| config.fps == 0) {
                durations.push(
                    u32::try_from(time.duration)
                        .map_err(|_| "Frame duration exceeds MP4 clock precision")?,
                )?;
            }
            // Keep the unmodified source for any additional output instants.
            let mut copy;
            let picture = if frames + 1 < end {
                copy = frame.clone();
                &mut copy
            } else {
                &mut frame
            };
            let picture_depth = picture.bit_depth();
            let elapsed = if paused {
                start_ms
            } else {
                start_ms.saturating_add(elapsed_ms)
            };
            if picture_depth > 8 {
                if !picture.is_high_bit_depth() {
                    return Err(format!(
                        "The decoded {}-bit picture has no full-precision planes",
                        picture_depth
                    ));
                }
                overlay.apply(
                    config,
                    elapsed,
                    &mut picture.y16,
                    &mut picture.u16_plane,
                    &mut picture.v16_plane,
                    chroma_step_x,
                    chroma_step_y,
                    space,
                    effective_workers,
                    options.workers.is_some(),
                    picture_depth,
                )?;
            } else {
                overlay.apply(
                    config,
                    elapsed,
                    &mut picture.y,
                    &mut picture.u,
                    &mut picture.v,
                    chroma_step_x,
                    chroma_step_y,
                    space,
                    effective_workers,
                    options.workers.is_some(),
                    8,
                )?;
            }
            check()?;
            if encoder.is_none() {
                encoder = Some(Encoder::new(
                    video,
                    (fps_num, fps_den),
                    config,
                    &options,
                    &topology,
                    &mut writer,
                    picture_depth,
                )?);
            }
            let (active_encoder, _) = encoder
                .as_mut()
                .ok_or("The picture encoder was not initialized")?;
            active_encoder.write_picture(&mut writer, &topology, picture, pts_us, frames == 0)?;
            frames += 1;
        }
        Ok(true)
    })?;
    drop(encoder);
    drop(overlay);
    check()?;
    if frames == 0 {
        return Err("The source does not hold a decodable picture".into());
    }
    let video_ticks: u128 = if !durations.as_slice().is_empty() {
        durations.as_slice().iter().map(|&d| u128::from(d)).sum()
    } else {
        u128::from(frames).saturating_mul(u128::from(delta))
    };
    if durations
        .as_slice()
        .iter()
        .any(|&duration| duration != delta)
    {
        let (values, lease) = durations.into_parts();
        writer.take_video_durations(values, lease, options.yolo)?;
    }

    let audio_limit = if truncated {
        Some((video_ticks, clock))
    } else {
        options.duration_ms.map(|ms| (u128::from(ms), 1000u32))
    };
    let mut audio_tracks = 0usize;
    let mut audio_samples = 0u64;
    for (audio, source_track) in tracks.iter().filter(|t| t.is_audio()).zip(source_audio) {
        check()?;
        if audio.sample_durations.len() != audio.sizes.len() {
            return Err("Incomplete source audio timing".into());
        }
        let keep = match audio_limit {
            Some((limit_ticks, limit_clock)) => trimmed_audio_sample_count(
                &audio.sample_durations,
                audio.timescale,
                audio.start_delay_ms,
                audio.media_start,
                limit_ticks,
                limit_clock,
            ),
            None => audio.sample_durations.len(),
        };
        if keep == 0 {
            continue;
        }
        let index = writer.add_source_audio_track(source_track)?;
        audio_tracks += 1;
        let largest = audio.sizes[..keep].iter().copied().max().unwrap_or(0) as usize;
        let _memory = crate::memory_budget::BudgetLease::reserve(
            "teleprompter audio sample",
            largest as u64,
            options.yolo,
        )?;
        let mut sample = Vec::new();
        sample
            .try_reserve_exact(largest)
            .map_err(|e| format!("Cannot allocate audio: {e}"))?;
        for (i, &duration) in audio.sample_durations[..keep].iter().enumerate() {
            check()?;
            mp4::read_sample_into(&mut file, audio, i, &mut sample)
                .map_err(|e| format!("Cannot read the audio sample: {e}"))?;
            writer.write_audio_sample_with_duration(index, &sample, duration)?;
            audio_samples += 1;
        }
    }

    writer.finish_with_check(&check)?;
    check()?;
    stage.sync()?;
    let source_unchanged = source_bytes == source_size()?
        && digest == content_digest_with_check(&options.source, check)?;
    if !source_unchanged {
        return Err("The source changed during the render".into());
    }
    let bytes = stage.publish(&options.output, options.overwrite, cancel)?;
    Ok(json!({
        "operation": OPERATION,
        "action": "render",
        "source": options.source.display().to_string(),
        "output": options.output.display().to_string(),
        "width": width,
        "height": height,
        "fps": if fps_den == 1 { json!(fps_num) } else { json!(f64::from(fps_num) / f64::from(fps_den)) },
        "fps_num": fps_num,
        "fps_den": fps_den,
        "bitrate_kbps": config.bitrate_kbps,
        "codec": config.codec,
        "container": config.container,
        "frames": frames,
        "audio_tracks": audio_tracks,
        "audio_samples": audio_samples,
        "workers": effective_workers,
        "source_bytes": source_bytes,
        "source_unchanged": source_unchanged,
        "bytes": bytes,
    }))
}

/// A stage owns only the file it created. Keep a handle across finalization
/// so the byte count and the path we publish refer to the same output.
struct Stage {
    path: PathBuf,
    file: File,
}

impl Stage {
    fn create(target: &Path) -> R<Self> {
        if let Some(parent) = target.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)
                .map_err(|e| format!("Cannot create {}: {e}", parent.display()))?;
        }
        let mut nonce = [0u8; 16];
        getrandom::fill(&mut nonce).map_err(|e| format!("Cannot allocate a stage name: {e}"))?;
        let path = target.with_file_name(format!(
            ".teleprompter-{:032x}.part",
            u128::from_ne_bytes(nonce)
        ));
        let file = File::create_new(&path)
            .map_err(|e| format!("Cannot create {}: {e}", path.display()))?;
        Ok(Self { path, file })
    }

    fn sync(&self) -> R<()> {
        self.file
            .sync_all()
            .map_err(|e| format!("Cannot sync the output: {e}"))
    }

    fn measured_bytes(&self) -> R<u64> {
        let meta = self
            .file
            .metadata()
            .map_err(|e| format!("Cannot measure the output: {e}"))?;
        let stored = fs::symlink_metadata(&self.path)
            .map_err(|e| format!("Cannot inspect the staged output: {e}"))?;
        if !stored.is_file() || stored.len() != meta.len() {
            return Err("The staged output was replaced".into());
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            if (meta.dev(), meta.ino()) != (stored.dev(), stored.ino()) {
                return Err("The staged output was replaced".into());
            }
        }
        #[cfg(windows)]
        {
            use disc_os_ffi::fs::file_identity;
            let named =
                File::open(&self.path).map_err(|e| format!("Cannot reopen the output: {e}"))?;
            if !matches!((file_identity(&self.file), file_identity(&named)),
                (Some(held), Some(current)) if held == current)
            {
                return Err("The staged output was replaced".into());
            }
        }
        Ok(meta.len())
    }

    fn publish(mut self, target: &Path, overwrite: bool, cancel: Option<&AtomicBool>) -> R<u64> {
        let bytes = self.measured_bytes()?;
        if bytes == 0 {
            return Err("The staged output is empty".into());
        }
        check_cancelled(cancel)?;
        let result = if overwrite {
            fs::rename(&self.path, target)
        } else {
            disc_os_ffi::fs::atomic_move_no_replace(&self.path, target)
        };
        match result {
            Ok(()) => self.path.clear(),
            Err(e) if !overwrite && e.kind() == std::io::ErrorKind::Unsupported => {
                fs::hard_link(&self.path, target)
                    .map_err(|e| format!("Cannot publish {}: {e}", target.display()))?;
            }
            Err(e) => return Err(format!("Cannot publish {}: {e}", target.display())),
        }
        Ok(bytes)
    }
}

impl Drop for Stage {
    fn drop(&mut self) {
        if !self.path.as_os_str().is_empty() && self.measured_bytes().is_ok() {
            let _ = fs::remove_file(&self.path);
        }
    }
}

fn session_name(input: &Value) -> R<String> {
    let name = text_field(input, "session")?.unwrap_or_default();
    let id = name.trim();
    if id.is_empty() {
        return Err("The teleprompter session needs a session name".into());
    }
    if id.contains(['/', '\\', ':']) || id.contains("..") || id == "." {
        return Err("The session name must not contain a path separator".into());
    }
    Ok(id.to_owned())
}

fn read_session(id: &str) -> R<Session> {
    let path = session_path(id);
    let body = std::fs::read(&path)
        .map_err(|error| format!("Cannot read the session {}: {error}", path.display()))?;
    let session: Session = serde_json::from_slice(&body)
        .map_err(|error| format!("Cannot read the session: {error}"))?;
    if session.id != id || session.config.fps_den == 0 {
        return Err("Invalid teleprompter session name or frame rate".into());
    }
    Ok(session)
}

fn replace_file(path: &Path, bytes: &[u8]) -> R<()> {
    write_output(path, bytes, true).map(|_| ())
}

/// The display and the headless frame sink share the same straight-alpha
/// renderer. Only the current frame and glyph coverage are retained.
pub struct LiveFrame {
    session: Session,
    overlay: Overlay,
    pub rgba: Vec<u8>,
    pub elapsed_ms: u64,
    _memory: crate::memory_budget::HostMemoryLease,
    drawn_at: std::time::Instant,
}

impl LiveFrame {
    fn new(session: Session, now: u64) -> R<Self> {
        let overlay = Overlay::new(&session.config, session.width, session.height, false)?;
        let bytes = picture_bytes(session.width, session.height, 4)?;
        let memory = crate::memory_budget::reserve_host_memory(bytes as u64, 0)?;
        let mut frame = Self {
            session,
            overlay,
            rgba: zero_bytes(bytes)?,
            elapsed_ms: 0,
            _memory: memory,
            drawn_at: std::time::Instant::now(),
        };
        frame.draw(now);
        Ok(frame)
    }

    pub fn open(id: &str) -> R<Self> {
        let name = session_name(&json!({"session":id}))?;
        Self::new(read_session(&name)?, now_ms())
    }

    pub fn session(&self) -> &Session {
        &self.session
    }

    pub fn due(&self) -> bool {
        let (num, den) = self.session.rate();
        // SI definition: 1 second = 1,000,000,000 nanoseconds (10^9 ns/s).
        self.session.state == "running"
            && self.drawn_at.elapsed().as_nanos() * u128::from(num)
                >= 1_000_000_000 * u128::from(den)
    }

    /// Follow controls issued from another product window, the CLI or RPC.
    pub fn refresh(&mut self) -> R<()> {
        let latest = read_session(&self.session.id)?;
        let now = now_ms();
        if latest.config != self.session.config
            || latest.width != self.session.width
            || latest.height != self.session.height
        {
            *self = Self::new(latest, now)?;
        } else {
            self.session = latest;
            if self.elapsed_ms != self.session.elapsed_ms(now) {
                self.draw(now);
            }
        }
        Ok(())
    }

    fn draw(&mut self, now: u64) {
        use crate::media_pipeline::compute::{active_pool_threads, parallel_for};
        self.drawn_at = std::time::Instant::now();
        self.elapsed_ms = self.session.elapsed_ms(now);
        let config = &self.session.config;
        self.overlay.draw(config, self.elapsed_ms);
        let text = &self.overlay.text_coverage;
        let band = &self.overlay.band_coverage;
        let workers = active_pool_threads(self.session.height as usize);
        let block = text.len().div_ceil(workers);
        // Each job owns an independent slice of the destination. Geometry
        // and the script clock are fixed before work reaches the shared pool.
        let chunks: Vec<_> = self
            .rgba
            .chunks_mut(4 * block)
            .map(std::sync::Mutex::new)
            .collect();
        parallel_for(chunks.len(), |index| {
            let mut chunk = chunks[index].lock().unwrap_or_else(|e| e.into_inner());
            chunk.fill(0);
            let start = index * block;
            for (offset, pixel) in chunk.chunks_exact_mut(4).enumerate() {
                let i = start + offset;
                if text[i] == 0 && band[i] == 0 {
                    continue;
                }
                let fg = f32::from(text[i]) * config.text_opacity / 255.0;
                let bg = f32::from(band[i]) * config.background_opacity / 255.0 * (1.0 - fg);
                let alpha = fg + bg;
                if alpha > 0.0 {
                    for (channel, sample) in pixel[..3].iter_mut().enumerate() {
                        *sample = ((fg * f32::from(config.text_color[channel])
                            + bg * f32::from(config.background_color[channel]))
                            / alpha)
                            .round() as u8;
                    }
                    pixel[3] = (alpha * 255.0).round() as u8;
                }
            }
        });
    }
}

/// Start publishes the first frame before acknowledging playback. Each
/// control and status request pulls a fresh frame at the session clock.
fn playback(input: &Value, action: &str) -> R<Value> {
    let id = session_name(input)?;
    let directory = session_dir();
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("Cannot create {}: {error}", directory.display()))?;
    // A file handle owns the lock for just this action. A crash or a return
    // releases it, and a leftover file alone never blocks the session.
    let lock = std::fs::OpenOptions::new()
        .create(true)
        .truncate(false)
        .write(true)
        .open(directory.join(format!("{id}.lock")))
        .map_err(|e| format!("Cannot open the session lock: {e}"))?;
    lock.try_lock()
        .map_err(|e| format!("Cannot update the session: {e}"))?;
    let path = session_path(&id);
    let frame_path = directory.join(format!("{id}.png"));
    if action == "stop" {
        let stopped = match std::fs::remove_file(&path) {
            Ok(()) => true,
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            Err(e) => return Err(format!("Cannot stop the session: {e}")),
        };
        if stopped {
            if let Err(e) = std::fs::remove_file(&frame_path) {
                if e.kind() != std::io::ErrorKind::NotFound {
                    return Err(format!("Cannot release the session frame: {e}"));
                }
            }
        }
        return Ok(
            json!({"operation":OPERATION, "action":action, "session":id, "stopped":stopped}),
        );
    }

    let now = now_ms();
    let mut session = if action == "start" {
        let config = config_from_request(input)?;
        if config.text.trim().is_empty() {
            return Err("A live session needs text or a script".into());
        }
        let (width, height) = picture_size(input)?;
        Session {
            id,
            config,
            width,
            height,
            state: "running".into(),
            elapsed_ms: 0,
            started_at_ms: now,
            updated_at_ms: now,
        }
    } else {
        read_session(&id)?
    };
    let starting =
        matches!(action, "start" | "restart") || (action == "resume" && session.state == "paused");
    if action == "pause" && session.state == "running" {
        session.elapsed_ms = session.elapsed_ms(now);
        session.state = "paused".into();
    } else if starting {
        if action == "restart" {
            session.elapsed_ms = 0;
        }
        session.started_at_ms = now;
        session.state = "running".into();
    }

    let frame = LiveFrame::new(session, now)?;
    let mut session = frame.session;
    let bytes = crate::color_scopes::encode_rgba8_png(session.width, session.height, &frame.rgba)?;
    replace_file(&frame_path, &bytes)?;
    if action != "status" {
        session.updated_at_ms = now_ms();
        if starting {
            session.started_at_ms = session.updated_at_ms;
        }
        let body =
            serde_json::to_vec(&session).map_err(|e| format!("Cannot encode session: {e}"))?;
        replace_file(&path, &body)?;
    }
    let (num, den) = session.rate();
    Ok(json!({
        "operation": OPERATION,
        "action": action,
        "session": {
            "session": session.id,
            "state": session.state,
            "elapsed_ms": frame.elapsed_ms,
            "config": session.config.to_json(),
        },
        "frame": {
            "path": frame_path,
            "width": session.width,
            "height": session.height,
            "elapsed_ms": frame.elapsed_ms,
            "fps_num": num,
            "fps_den": den,
            "bytes": bytes.len(),
        }
    }))
}

/// Run the operation.
#[allow(dead_code)]
pub fn operation(input: &Value) -> R<Value> {
    operation_with_cancel(input, None)
}

/// A token belongs to one request. It never changes the live session clock.
pub fn operation_with_cancel(input: &Value, cancel: Option<&AtomicBool>) -> R<Value> {
    check_cancelled(cancel)?;
    let action = validate_request(input)?;
    match action.as_str() {
        "report" => report(&config_from_request(input)?),
        "preview" | "render" => {
            let session = if input.get("session").is_some_and(|v| !v.is_null()) {
                Some(read_session(&session_name(input)?)?)
            } else {
                None
            };
            let config = match &session {
                Some(s) => {
                    // The session owns the loaded text, even when the original
                    // script file is no longer present.
                    let mut config = s.config.clone();
                    export_settings(input, &mut config)?;
                    config
                }
                None => config_from_request(input)?,
            };
            if action == "preview" {
                preview(input, &config, session.as_ref())
            } else {
                render(input, &config, session.as_ref(), cancel)
            }
        }
        other => playback(input, other),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn config_with(text: &str) -> OverlayConfig {
        OverlayConfig {
            text: text.to_owned(),
            ..OverlayConfig::default()
        }
    }

    #[test]
    fn worker_counts_are_checked_before_conversion() {
        let parse = |workers: u64| {
            render_options(&json!({"source":"in.mp4", "output":"out.mp4", "workers":workers}))
                .map(|options| options.workers)
        };
        assert_eq!(parse(0).unwrap(), None);
        assert_eq!(parse(1).unwrap(), Some(1));
        assert_eq!(parse(u64::from(u32::MAX)).unwrap(), Some(u32::MAX));
        assert!(parse(u64::from(u32::MAX) + 1)
            .unwrap_err()
            .contains("workers"));
        assert!(parse(u64::MAX).unwrap_err().contains("workers"));
    }

    #[test]
    fn worker_bands_preserve_luma_and_chroma() {
        let mut config = config_with("Scene change");
        config.text_color = [244, 92, 26];
        config.background_color = [20, 58, 115];
        let mut overlay = Overlay::new(&config, 640, 362, false).unwrap();
        for (sx, sy) in [(2, 2), (2, 1), (1, 1)] {
            let mut draw = |workers| {
                let mut y = vec![32u8; 640 * 362];
                let mut u = vec![125u8; y.len() / (sx * sy) as usize];
                let mut v = vec![127u8; u.len()];
                overlay
                    .apply(
                        &config,
                        154,
                        &mut y,
                        &mut u,
                        &mut v,
                        sx,
                        sy,
                        ColorSpace::default(),
                        workers,
                        workers > 1,
                        8,
                    )
                    .unwrap();
                (y, u, v)
            };
            let serial = draw(1);
            let parallel = draw(7);
            assert!(serial.0.iter().any(|&y| y != 32));
            assert!(serial == parallel);
        }
    }

    #[test]
    fn ten_bit_overlay_keeps_uncovered_samples_at_full_precision() {
        let config = config_with("A");
        let mut overlay = Overlay::new(&config, 640, 360, false).unwrap();
        let mut y = vec![403u16; 640 * 360];
        let mut u = vec![511u16; 320 * 180];
        let mut v = vec![517u16; 320 * 180];
        overlay
            .apply(
                &config,
                0,
                &mut y,
                &mut u,
                &mut v,
                2,
                2,
                ColorSpace::default(),
                1,
                false,
                10,
            )
            .unwrap();
        assert_eq!(y[0], 403, "uncovered luma remains an exact 10-bit sample");
        assert!(
            y.iter().any(|&sample| sample != 403),
            "the prompter is composited"
        );
        assert!(y.iter().chain(&u).chain(&v).all(|&sample| sample <= 1023));
    }

    #[test]
    fn old_sessions_keep_the_original_export_defaults() {
        let mut saved = serde_json::to_value(config_with("CUE")).unwrap();
        let fields = saved.as_object_mut().unwrap();
        fields.remove("codec");
        fields.remove("container");
        let config: OverlayConfig = serde_json::from_value(saved).unwrap();
        assert_eq!(config.codec, VideoCodec::H264);
        assert_eq!(config.container, Container::Mp4);
    }

    #[test]
    fn missing_and_empty_stages_never_report_success() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("prompter-publication");
        let target = data.path.join("held.mov");
        fs::write(&target, b"previous").unwrap();
        let empty = Stage::create(&target).unwrap();
        let path = empty.path.clone();
        assert!(empty
            .publish(&target, true, None)
            .unwrap_err()
            .contains("empty"));
        assert!(!path.exists());
        let mut missing = Stage::create(&target).unwrap();
        missing.file.write_all(b"movie").unwrap();
        fs::rename(&missing.path, data.path.join("moved.mov")).unwrap();
        assert!(missing
            .publish(&target, true, None)
            .unwrap_err()
            .contains("inspect"));
        assert_eq!(fs::read(target).unwrap(), b"previous");
    }

    #[test]
    fn cancellation_during_payload_copy_removes_the_partial_movie() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("prompter-copy");
        let target = data.path.join("held.mov");
        fs::write(&target, b"previous").unwrap();
        let stage = Stage::create(&target).unwrap();
        let mut writer = mp4::Mp4Writer::create_with_file(
            &stage.path,
            stage.file.try_clone().unwrap(),
            320,
            180,
            30,
            &crate::media_pipeline::types::MediaTags::default(),
            &[],
        )
        .unwrap();
        writer.set_video_codec(*b"raw ", *b"    ", Vec::new());
        writer
            .write_video_sample(&vec![64; 320 * 180 * 3], true)
            .unwrap();
        let cancel = AtomicBool::new(false);
        let result = writer.finish_with_check(&|| {
            if stage.file.metadata().unwrap().len() > 8192 {
                cancel.store(true, Ordering::Release);
            }
            check_cancelled(Some(&cancel))
        });
        assert!(result.unwrap_err().contains("cancelled"));
        drop(stage);
        assert_eq!(fs::read(&target).unwrap(), b"previous");
        assert_eq!(fs::read_dir(&data.path).unwrap().count(), 1);
        assert!(operation(&json!({"action":"report"})).is_ok());
    }

    #[test]
    fn the_script_wraps_to_the_prompter_width() {
        let config = config_with("the quick brown fox jumps over the lazy dog again and again");
        let layout = layout_for(&config, 640, 480).unwrap();
        assert!(layout.lines.len() > 1);
        for line in &layout.lines {
            assert!(
                line.chars().count() * layout.cell_width as usize <= layout.usable_width as usize
            );
        }
    }

    #[test]
    fn the_script_is_drawn_over_the_picture() {
        let config = config_with("hello world");
        let layout = layout_for(&config, 640, 360).unwrap();
        let font = script_font().unwrap();
        let cells = 640 * 360;
        let mut text = vec![0u8; cells];
        let mut band = vec![0u8; cells];
        draw_script(&config, &layout, &font, 640, 360, 0, &mut text, &mut band);
        assert!(
            text.iter().any(|value| *value > 0),
            "the script must be drawn over the picture"
        );
        assert!(
            band.iter().any(|value| *value > 0),
            "the prompter band must be drawn over the picture"
        );
        // The script sits inside the prompter area, never above it.
        let first_row = (0..360)
            .find(|row| {
                text[row * 640..(row + 1) * 640]
                    .iter()
                    .any(|value| *value > 0)
            })
            .unwrap();
        assert!(
            first_row >= layout.origin_y as usize,
            "the script must stay inside the prompter area"
        );
    }

    #[test]
    fn the_drawn_script_moves_upward_as_the_session_runs() {
        let config = config_with("one\ntwo\nthree\nfour");
        let layout = layout_for(&config, 640, 360).unwrap();
        let font = script_font().unwrap();
        let cells = 640 * 360;
        let mut text = vec![0u8; cells];
        let mut band = vec![0u8; cells];
        draw_script(&config, &layout, &font, 640, 360, 0, &mut text, &mut band);
        let row_at = |map: &[u8]| {
            (0..360)
                .find(|row| {
                    map[row * 640..(row + 1) * 640]
                        .iter()
                        .any(|value| *value > 0)
                })
                .unwrap_or(usize::MAX)
        };
        let before = row_at(&text);
        text.iter_mut().for_each(|value| *value = 0);
        band.iter_mut().for_each(|value| *value = 0);
        draw_script(
            &config, &layout, &font, 640, 360, 1_000, &mut text, &mut band,
        );
        let after = row_at(&text);
        assert!(
            after < before,
            "the script must move upward (before={before}, after={after})"
        );
    }

    #[test]
    fn a_font_that_cannot_fit_the_prompter_area_is_refused() {
        let mut config = config_with("hello");
        config.font_size = 400;
        let error = layout_for(&config, 640, 360).unwrap_err();
        assert!(error.contains("does not fit"), "{error}");
    }

    #[test]
    fn the_operational_parameters_carry_no_artificial_caps() {
        let request = json!({
            "action": "report",
            "speed": 5_000.0,
            "font_size": 120,
            "line_spacing": 12.0,
            "margin_left": 9000,
            "margin_right": 10000,
            "margin_top": 11000,
            "margin_bottom": 12000,
            "fps": 480,
            "bitrate_kbps": 500_000,
        });
        let config = config_from_request(&request).unwrap();
        assert_eq!(config.speed, 5_000.0);
        assert_eq!(config.font_size, 120);
        assert_eq!(config.line_spacing, 12.0);
        let layout = layout_for(&config, 25_000, 35_000).unwrap();
        assert_eq!((layout.usable_width, layout.visible_height), (6000, 12_000));
        assert_eq!(config.fps, 480);
        assert_eq!(config.bitrate_kbps, 500_000);
        assert_eq!(
            config_from_request(&json!({"bitrate_kbps": 2}))
                .unwrap()
                .bitrate_kbps,
            2
        );
    }

    #[test]
    fn unrepresentable_sizes_are_local_errors_before_rasterization() {
        for size in [1_000_000_000u32, u32::MAX] {
            let mut config = config_with("test");
            config.font_size = size;
            assert!(layout_for(&config, 320, 180)
                .unwrap_err()
                .contains("font_size"));
            assert!(config_from_request(&json!({"font_size":size}))
                .unwrap_err()
                .contains("font_size"));
        }
        for field in [
            "margin_left",
            "margin_right",
            "margin_top",
            "margin_bottom",
            "fps",
            "fps_den",
            "bitrate_kbps",
        ] {
            let error =
                config_from_request(&json!({(field): u64::from(u32::MAX) + 1})).unwrap_err();
            assert!(error.contains(field), "{error}");
        }
        for field in ["fps_den", "bitrate_kbps", "font_size"] {
            assert!(config_from_request(&json!({(field): 0})).is_err());
        }
        assert!(config_from_request(&json!({"line_spacing":1e100})).is_err());
        assert!(layout_for(&config_with("test"), 320, 180).is_ok());
    }

    #[test]
    fn output_instants_follow_the_exact_media_clock() {
        assert_eq!(output_end(1, 30, 480, 1).unwrap(), 16);
        assert_eq!(output_end(1001, 30000, 30000, 1001).unwrap(), 1);
        assert_eq!(output_end(1002, 30000, 30000, 1001).unwrap(), 2);
        assert_eq!(timestamp_us(1, 480).unwrap(), 2083);
        assert_eq!(timestamp_us(1001, 30000).unwrap(), 33367);
        assert_eq!(timestamp_us(2, 1).unwrap(), 2_000_000);
    }

    #[test]
    fn the_script_scrolls_upward_at_the_configured_speed() {
        let config = config_with("one\ntwo\nthree\nfour");
        let layout = layout_for(&config, 640, 480).unwrap();
        let start = layout.scroll_pixels(&config, 0);
        let later = layout.scroll_pixels(&config, 1_000);
        assert!(later > start, "the script must travel upward");
        let expected = f64::from(layout.line_height) * config.speed;
        assert!((later - expected).abs() < 1.0);
    }

    #[test]
    fn the_start_delay_holds_the_script_still() {
        let mut config = config_with("one\ntwo\nthree");
        config.start_delay_ms = 2_000;
        let layout = layout_for(&config, 640, 480).unwrap();
        assert_eq!(layout.scroll_pixels(&config, 0), 0.0);
        assert_eq!(layout.scroll_pixels(&config, 1_999), 0.0);
        assert_eq!(layout.scroll_pixels(&config, 2_000), 0.0);
        assert!(layout.scroll_pixels(&config, 2_001) > 0.0);
    }

    #[test]
    fn a_looped_script_returns_to_the_first_line() {
        let mut config = config_with("one\ntwo\nthree");
        config.loop_script = true;
        let layout = layout_for(&config, 640, 480).unwrap();
        let period = f64::from(layout.line_height) * 2.0;
        let at_period = layout.scroll_pixels(&config, (period / config.speed * 1000.0) as u64);
        assert!(at_period.abs() < 1.0 || (at_period - period).abs() < 1.0);
    }

    #[test]
    fn the_prompter_area_must_not_be_empty() {
        let mut config = config_with("hello");
        config.margin_left = 400;
        config.margin_right = 400;
        assert!(layout_for(&config, 640, 480).is_err());
    }

    #[test]
    fn colours_follow_the_picture_matrix() {
        let bt709_limited = ColorSpace::from_track(Some(1), Some(false), 1920);
        let bt601_limited = ColorSpace::from_track(Some(6), Some(false), 640);
        let bt709_full = ColorSpace::from_track(Some(1), Some(true), 1920);
        let bt601_full = ColorSpace::from_track(Some(6), Some(true), 640);
        assert_eq!(bt709_limited.matrix, 1);
        assert_eq!(bt601_limited.matrix, 6);

        // White maps identically across matrices in limited range.
        let (y, u, v) = bt709_limited.rgb_to_yuv([255, 255, 255]);
        assert!((y - 235.0).abs() < 0.01);
        assert!((u - 128.0).abs() < 0.01);
        assert!((v - 128.0).abs() < 0.01);

        // Saturated primaries must follow distinct BT.709 vs BT.601 coefficients.
        let (y709_r, u709_r, v709_r) = bt709_limited.rgb_to_yuv([255, 0, 0]);
        let (y601_r, u601_r, v601_r) = bt601_limited.rgb_to_yuv([255, 0, 0]);
        assert!(
            (y709_r - (16.0 + 219.0 * 0.2126)).abs() < 0.02,
            "BT.709 red Y={y709_r}"
        );
        assert!(
            (y601_r - (16.0 + 219.0 * 0.299)).abs() < 0.02,
            "BT.601 red Y={y601_r}"
        );
        assert!(
            (y601_r - y709_r) > 18.0,
            "BT.709 and BT.601 red luma must differ"
        );
        assert!(
            (u709_r - u601_r).abs() > 10.0,
            "BT.709 and BT.601 red Cb must differ"
        );
        assert!((v709_r - 240.0).abs() < 0.02 && (v601_r - 240.0).abs() < 0.02);

        let (y709_g, _, _) = bt709_limited.rgb_to_yuv([0, 255, 0]);
        let (y601_g, _, _) = bt601_limited.rgb_to_yuv([0, 255, 0]);
        assert!(
            (y709_g - (16.0 + 219.0 * 0.7152)).abs() < 0.02,
            "BT.709 green Y={y709_g}"
        );
        assert!(
            (y601_g - (16.0 + 219.0 * 0.587)).abs() < 0.02,
            "BT.601 green Y={y601_g}"
        );

        let (y709_b, u709_b, _) = bt709_limited.rgb_to_yuv([0, 0, 255]);
        let (y601_b, u601_b, _) = bt601_limited.rgb_to_yuv([0, 0, 255]);
        assert!(
            (y709_b - (16.0 + 219.0 * 0.0722)).abs() < 0.02,
            "BT.709 blue Y={y709_b}"
        );
        assert!(
            (y601_b - (16.0 + 219.0 * 0.114)).abs() < 0.02,
            "BT.601 blue Y={y601_b}"
        );
        assert!((u709_b - 240.0).abs() < 0.02 && (u601_b - 240.0).abs() < 0.02);

        // Full-range BT.601 must also differ from full-range BT.709.
        let (y709_full_r, _, _) = bt709_full.rgb_to_yuv([255, 0, 0]);
        let (y601_full_r, _, _) = bt601_full.rgb_to_yuv([255, 0, 0]);
        assert!((y709_full_r - 255.0 * 0.2126).abs() < 0.02);
        assert!((y601_full_r - 255.0 * 0.299).abs() < 0.02);

        // Round-trip all primaries, secondaries, black and white across every
        // matrix and range combination, both floating-point and 8-bit quantized.
        let palette = [
            [0, 0, 0],
            [255, 255, 255],
            [255, 0, 0],
            [0, 255, 0],
            [0, 0, 255],
            [255, 255, 0],
            [0, 255, 255],
            [255, 0, 255],
            [244, 92, 26],
            [20, 58, 115],
        ];
        for space in [bt709_limited, bt601_limited, bt709_full, bt601_full] {
            for rgb in palette {
                let (yy, uu, vv) = space.rgb_to_yuv(rgb);
                let exact = space.yuv_to_rgb(yy, uu, vv);
                for ch in 0..3 {
                    assert!(
                        exact[ch].abs_diff(rgb[ch]) <= 1,
                        "matrix={} full={} rgb={rgb:?} -> yuv=({yy},{uu},{vv}) -> {exact:?}",
                        space.matrix,
                        space.full_range
                    );
                }
                let q = space.yuv_to_rgb(yy.round(), uu.round(), vv.round());
                for ch in 0..3 {
                    assert!(
                        q[ch].abs_diff(rgb[ch]) <= 2,
                        "quantized matrix={} full={} rgb={rgb:?} -> {q:?}",
                        space.matrix,
                        space.full_range
                    );
                }
            }
        }
    }

    #[test]
    fn odd_sized_chroma_geometry_and_compositing_preserve_layout() {
        // Odd width (853x480), odd height (854x481), and odd both (853x481)
        // use ceiling chroma dimensions for 4:2:0 and 4:2:2.
        assert_eq!(chroma_geometry(853, 480, 427 * 240), (2, 2));
        assert_eq!(chroma_geometry(853, 480, 427 * 480), (2, 1));
        assert_eq!(chroma_geometry(853, 480, 853 * 480), (1, 1));
        assert_eq!(chroma_geometry(854, 481, 427 * 241), (2, 2));
        assert_eq!(chroma_geometry(854, 481, 427 * 481), (2, 1));
        assert_eq!(chroma_geometry(853, 481, 427 * 241), (2, 2));
        assert_eq!(chroma_geometry(853, 481, 427 * 481), (2, 1));
        assert_eq!(chroma_geometry(853, 481, 853 * 481), (1, 1));

        // Verify serial vs parallel compositing and preview RGB conversion on
        // odd 4:2:0 planes produce aligned, shear-free chroma rows.
        let mut config = config_with("ODD FRAME CHECK");
        config.text_color = [0, 255, 0];
        config.text_opacity = 0.0;
        config.background_color = [255, 0, 0];
        config.background_opacity = 1.0;
        config.margin_left = 0;
        config.margin_right = 0;
        config.margin_top = 0;
        config.margin_bottom = 0;
        let space = ColorSpace::default();
        let (exp_y, exp_u, exp_v) = space.rgb_to_yuv(config.background_color);

        for (w, h) in [(853u32, 480u32), (321u32, 181u32)] {
            let cw = w.div_ceil(2) as usize;
            let ch = h.div_ceil(2) as usize;
            let mut overlay = Overlay::new(&config, w, h, false).unwrap();
            let (sx, sy) = chroma_geometry(w, h, cw * ch);
            assert_eq!((sx, sy), (2, 2), "4:2:0 for {w}x{h}");

            let mut run = |workers| {
                let mut y = vec![32u8; (w * h) as usize];
                let mut u = vec![128u8; cw * ch];
                let mut v = vec![128u8; cw * ch];
                overlay
                    .apply(
                        &config,
                        0,
                        &mut y,
                        &mut u,
                        &mut v,
                        sx,
                        sy,
                        space,
                        workers,
                        workers > 1,
                        8,
                    )
                    .unwrap();
                (y, u, v)
            };
            let serial = run(1);
            let parallel = run(5);
            assert_eq!(
                serial, parallel,
                "serial and parallel bands must match for {w}x{h}"
            );

            // Top row sits above the prompter band and stays neutral.
            for col in 0..cw {
                assert_eq!(serial.1[col], 128, "top row U drifted at {w}x{h} col={col}");
                assert_eq!(serial.2[col], 128, "top row V drifted at {w}x{h} col={col}");
            }
            // Bottom chroma row (including the rightmost odd column) holds red.
            let last_row = ch - 1;
            for col in [0, cw / 2, cw - 1] {
                let idx = last_row * cw + col;
                assert!(
                    serial.1[idx].abs_diff(exp_u.round() as u8) <= 1
                        && serial.2[idx].abs_diff(exp_v.round() as u8) <= 1,
                    "{w}x{h} bottom chroma ({last_row},{col}) got ({},{}) expected ({exp_u},{exp_v})",
                    serial.1[idx],
                    serial.2[idx]
                );
            }
            let last_y = serial.0[(h as usize - 1) * w as usize + (w as usize - 1)];
            assert!(
                last_y.abs_diff(exp_y.round() as u8) <= 1,
                "{w}x{h} bottom-right Y={last_y} expected {exp_y}"
            );

            // Preview conversion must also use ceiling chroma width with no row shear.
            let pic = PrompterPicture {
                width: w,
                height: h,
                y: serial.0,
                u: serial.1,
                v: serial.2,
                space,
            };
            let frame = picture_to_frame(&pic, space, sx, sy).unwrap();
            let top_idx = (w as usize) - 1;
            assert!(
                frame.red[top_idx].abs_diff(frame.green[top_idx]) <= 514
                    && frame.red[top_idx].abs_diff(frame.blue[top_idx]) <= 514,
                "{w}x{h} top-right pixel should be neutral"
            );
            let bot_idx = (h as usize - 1) * w as usize + (w as usize - 1);
            assert!(
                frame.red[bot_idx] / 257 >= 250
                    && frame.green[bot_idx] / 257 <= 5
                    && frame.blue[bot_idx] / 257 <= 5,
                "{w}x{h} bottom-right pixel should be red, got ({},{},{})",
                frame.red[bot_idx] / 257,
                frame.green[bot_idx] / 257,
                frame.blue[bot_idx] / 257
            );
        }
    }

    #[test]
    fn bt2020_and_bt470bg_matrices_are_preserved_and_accurate() {
        let bt2020_limited = ColorSpace::from_track(Some(9), Some(false), 1920);
        let bt2020_full = ColorSpace::from_track(Some(9), Some(true), 640);
        let bt470bg_limited = ColorSpace::from_track(Some(5), Some(false), 1920);
        let bt709_limited = ColorSpace::from_track(Some(1), Some(false), 1920);
        let bt601_limited = ColorSpace::from_track(Some(6), Some(false), 640);
        assert_eq!(bt2020_limited.matrix, 9);
        assert_eq!(bt2020_full.matrix, 9);
        assert_eq!(bt470bg_limited.matrix, 5);

        // BT.2020 NCL coefficients: Kr = 0.2627, Kg = 0.6780, Kb = 0.0593.
        let (y2020_r, u2020_r, v2020_r) = bt2020_limited.rgb_to_yuv([255, 0, 0]);
        let (y709_r, _, _) = bt709_limited.rgb_to_yuv([255, 0, 0]);
        let (y601_r, _, _) = bt601_limited.rgb_to_yuv([255, 0, 0]);
        assert!(
            (y2020_r - (16.0 + 219.0 * 0.2627)).abs() < 0.02,
            "BT.2020 red Y={y2020_r}"
        );
        assert!((y2020_r - y709_r) > 10.0 && (y601_r - y2020_r) > 7.0);
        assert!((v2020_r - 240.0).abs() < 0.02);
        let exp_u2020_r = 128.0 + 224.0 * (-0.2627 / (2.0 * (1.0 - 0.0593)));
        assert!(
            (u2020_r - exp_u2020_r).abs() < 0.02,
            "BT.2020 red U={u2020_r}"
        );

        let (y2020_g, _, _) = bt2020_limited.rgb_to_yuv([0, 255, 0]);
        assert!(
            (y2020_g - (16.0 + 219.0 * 0.6780)).abs() < 0.02,
            "BT.2020 green Y={y2020_g}"
        );
        let (y2020_b, u2020_b, _) = bt2020_limited.rgb_to_yuv([0, 0, 255]);
        assert!(
            (y2020_b - (16.0 + 219.0 * 0.0593)).abs() < 0.02,
            "BT.2020 blue Y={y2020_b}"
        );
        assert!((u2020_b - 240.0).abs() < 0.02);

        // Full-range BT.2020 and BT.470BG round-trip cleanly.
        let (y2020_full_r, _, _) = bt2020_full.rgb_to_yuv([255, 0, 0]);
        assert!((y2020_full_r - 255.0 * 0.2627).abs() < 0.02);
        let (y470_r, _, _) = bt470bg_limited.rgb_to_yuv([255, 0, 0]);
        assert!((y470_r - y601_r).abs() < 0.01);

        for space in [bt2020_limited, bt2020_full, bt470bg_limited] {
            for rgb in [
                [0, 0, 0],
                [255, 255, 255],
                [255, 0, 0],
                [0, 255, 0],
                [0, 0, 255],
                [244, 92, 26],
                [20, 58, 115],
            ] {
                let (y, u, v) = space.rgb_to_yuv(rgb);
                let out = space.yuv_to_rgb(y, u, v);
                for ch in 0..3 {
                    assert!(
                        out[ch].abs_diff(rgb[ch]) <= 1,
                        "matrix={} full={} rgb={rgb:?} -> {out:?}",
                        space.matrix,
                        space.full_range
                    );
                }
            }
        }
    }

    #[test]
    fn duration_limit_excludes_frames_starting_at_or_after_cutoff() {
        // 30 fps with 500 ms limit: frames 0..=14 (< 500 ms) included, frame 15 (= 500 ms) excluded.
        assert!(!reached_duration_limit(0, 30, 500));
        assert!(!reached_duration_limit(14, 30, 500));
        assert!(reached_duration_limit(15, 30, 500));

        // 30 fps with 200 ms limit: frames 0..=5 included, frame 6 (= 200 ms) excluded.
        assert!(!reached_duration_limit(5, 30, 200));
        assert!(reached_duration_limit(6, 30, 200));

        // Sub-millisecond timestamp just before 500 ms (499.6 ms) is NOT prematurely cut off.
        assert!(!reached_duration_limit(4996, 10_000, 500));
        assert!(reached_duration_limit(5000, 10_000, 500));

        // Fractional NTSC 29.97 fps (30000/1001).
        assert!(!reached_duration_limit(14 * 1001, 30_000, 500));
        assert!(reached_duration_limit(15 * 1001, 30_000, 500));

        // Zero duration_ms is refused upfront.
        let err = render_options(&json!({
            "source": "in.mp4",
            "output": "out.mp4",
            "duration_ms": 0,
        }))
        .err()
        .expect("zero duration_ms must be refused");
        assert!(err.contains("duration_ms"), "{err}");
    }

    #[test]
    fn trimmed_audio_accounts_for_timescale_delay_and_priming() {
        // 15 frames @ 30 fps = 500.0 ms -> 24000 ticks @ 48 kHz = 23 AAC packets (23552 <= 24000).
        let aac_48k = vec![1024u32; 95];
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 0, 0, 15, 30),
            23
        );

        // 15 frames @ 30 fps @ 44.1 kHz = 22050 ticks -> 21 AAC packets (21504 <= 22050).
        let aac_44k = vec![1024u32; 90];
        assert_eq!(
            trimmed_audio_sample_count(&aac_44k, 44_100, 0, 0, 15, 30),
            21
        );

        // 16 frames @ 30 fps = 533.333... ms -> 25600 ticks @ 48 kHz = 25 AAC packets.
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 0, 0, 16, 30),
            25
        );

        // 16 frames @ 30 fps @ 44.1 kHz = 23520 ticks -> 22 AAC packets (22528 <= 23520).
        assert_eq!(
            trimmed_audio_sample_count(&aac_44k, 44_100, 0, 0, 16, 30),
            22
        );

        // Priming samples (`media_start = 1024`) are preserved in addition to playable audio.
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 0, 1024, 15, 30),
            24
        );
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 0, 1024, 16, 30),
            26
        );

        // A start delay reduces the playable window; a delay at or beyond video drops the track.
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 100, 0, 15, 30),
            18
        );
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 500, 0, 15, 30),
            0
        );

        // Priming-only coverage with zero playable ticks produces zero samples.
        assert_eq!(
            trimmed_audio_sample_count(&aac_48k, 48_000, 520, 1024, 16, 30),
            0
        );
    }

    #[test]
    fn preview_honours_overwrite_and_protects_existing_files() {
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("teleprompter-preview-overwrite");
        let output = data.path.join("preview.png");
        operation(&json!({
            "action": "preview",
            "output": output,
            "text": "FIRST",
            "width": 160,
            "height": 90,
            "font_size": 2,
            "margin_left": 4,
            "margin_right": 4,
            "margin_top": 4,
            "margin_bottom": 4,
        }))
        .unwrap();
        let first = fs::read(&output).unwrap();
        let refused = operation(&json!({
            "action": "preview",
            "output": output,
            "text": "SECOND",
            "width": 160,
            "height": 90,
            "font_size": 2,
            "margin_left": 4,
            "margin_right": 4,
            "margin_top": 4,
            "margin_bottom": 4,
        }))
        .unwrap_err();
        assert!(refused.contains("already exists"), "{refused}");
        assert_eq!(fs::read(&output).unwrap(), first);

        operation(&json!({
            "action": "preview",
            "output": output,
            "text": "SECOND",
            "width": 160,
            "height": 90,
            "font_size": 2,
            "margin_left": 4,
            "margin_right": 4,
            "margin_top": 4,
            "margin_bottom": 4,
            "overwrite": true,
            "workers": 2,
            "yolo": true,
        }))
        .unwrap();
        let second = fs::read(&output).unwrap();
        assert_ne!(second, first);
        assert_eq!(&second[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn an_unknown_action_is_refused() {
        let error = validate_request(&json!({"action": "wobble"})).unwrap_err();
        assert!(error.contains("wobble"));
    }

    #[test]
    fn a_render_without_a_source_is_refused() {
        let error = validate_request(&json!({"action": "render"})).unwrap_err();
        assert!(error.contains("source"));
    }

    #[test]
    fn the_request_fields_are_read() {
        let config = config_from_request(&json!({
            "text": "hello",
            "font_size": 4,
            "speed": 2.5,
            "alignment": "left",
            "mirror": true,
            "text_color": "#112233",
            "text_opacity": 0.5,
        }))
        .unwrap();
        assert_eq!(config.font_size, 4);
        assert_eq!(config.speed, 2.5);
        assert_eq!(config.alignment, "left");
        assert!(config.mirror);
        assert_eq!(config.text_color, [0x11, 0x22, 0x33]);
        assert_eq!(config.text_opacity, 0.5);
    }

    #[test]
    fn a_bad_colour_is_refused() {
        let error = config_from_request(&json!({"text_color": "green"})).unwrap_err();
        assert!(error.contains("#RRGGBB"));
    }

    #[test]
    fn a_session_runs_pauses_and_resumes() {
        let _lock = crate::overrides::test_env_lock();
        let _data = crate::overrides::TestDataDir::new("teleprompter-session");
        let response = operation(&json!({
            "action": "start",
            "session": "prompter",
            "text": "one\ntwo",
            "width": 320,
            "height": 180,
        }))
        .unwrap();
        assert_eq!(response["session"]["state"], "running");
        let paused = operation(&json!({"action": "pause", "session": "prompter"})).unwrap();
        assert_eq!(paused["session"]["state"], "paused");
        let resumed = operation(&json!({"action": "resume", "session": "prompter"})).unwrap();
        assert_eq!(resumed["session"]["state"], "running");
        let stopped = operation(&json!({"action": "stop", "session": "prompter"})).unwrap();
        assert_eq!(stopped["stopped"], true);
    }

    #[test]
    fn explicit_worker_counts_above_host_cores_and_yolo_topology_are_honored() {
        let host_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .max(1);
        let (yolo_topo, yolo_workers) = resolve_topology(true, None);
        assert_eq!(
            yolo_topo.memory.policy,
            crate::media_pipeline::types::MemoryPolicy::Yolo
        );
        assert_eq!(yolo_topo.memory.resident_ceiling_bytes, u64::MAX);
        assert!(yolo_topo.accelerators_enabled);
        assert_eq!(yolo_workers, host_cores);

        let requested = (host_cores + 4) as u32;
        let (explicit_topo, effective) = resolve_topology(false, Some(requested));
        assert_eq!(explicit_topo.default_workers, requested as usize);
        assert_eq!(effective, requested as usize);

        let mut config = config_with("R16 EXPLICIT WORKERS");
        config.text_color = [250, 210, 40];
        config.background_color = [18, 34, 62];
        let mut overlay = Overlay::new(&config, 320, 180, false).unwrap();
        let mut run = |workers, explicit| {
            let mut y = vec![48u8; 320 * 180];
            let mut u = vec![128u8; 160 * 90];
            let mut v = vec![128u8; 160 * 90];
            overlay
                .apply(
                    &config,
                    0,
                    &mut y,
                    &mut u,
                    &mut v,
                    2,
                    2,
                    ColorSpace::default(),
                    workers,
                    explicit,
                    8,
                )
                .unwrap();
            (y, u, v)
        };
        let serial = run(1, false);
        let explicit_high = run(requested as usize, true);
        assert!(serial.0.iter().any(|&sample| sample != 48));
        assert_eq!(serial, explicit_high);
    }
}
