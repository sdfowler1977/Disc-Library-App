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
use std::io::Write;
use std::path::{Component, Path, PathBuf};

use crate::motion_graphics::{self as lettering, Font, Glyph, GlyphCoverage};

type R<T> = Result<T, String>;

/// Name the operation is published under.
pub const OPERATION: &str = "teleprompter_overlay";

/// Every action the operation answers to.
pub const ACTIONS: &[&str] = &[
    "report",
    "preview",
    "render",
    "start",
    "pause",
    "resume",
    "restart",
    "status",
    "stop",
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
    /// Matrix coefficients: one for BT.709, six for BT.601.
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
    pub fn from_track(matrix: Option<u8>, full_range: Option<bool>, width: u32) -> Self {
        let matrix = matrix
            .map(u16::from)
            .filter(|value| matches!(*value, 1 | 6))
            .unwrap_or_else(|| if width >= 1280 { 1 } else { 6 });
        Self {
            matrix,
            full_range: full_range.unwrap_or(false),
        }
    }

    /// Convert an eight bit red, green and blue triple into luma and chroma.
    pub fn rgb_to_yuv(&self, rgb: [u8; 3]) -> (f32, f32, f32) {
        let r = f32::from(rgb[0]);
        let g = f32::from(rgb[1]);
        let b = f32::from(rgb[2]);
        if self.full_range {
            let y = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255.0;
            let u = 0.5 + 0.5389 * (b / 255.0 - y);
            let v = 0.5 + 0.6350 * (r / 255.0 - y);
            return (y * 255.0, u * 255.0, v * 255.0);
        }
        match self.matrix {
            6 => (
                16.0 + (65.738 * r + 129.057 * g + 25.064 * b) / 255.0,
                128.0 + (-37.945 * r - 74.494 * g + 112.439 * b) / 255.0,
                128.0 + (112.439 * r - 94.154 * g - 18.285 * b) / 255.0,
            ),
            _ => (
                16.0 + (65.481 * r + 128.553 * g + 24.966 * b) / 255.0,
                128.0 + (-37.797 * r - 74.203 * g + 112.0 * b) / 255.0,
                128.0 + (112.0 * r - 93.786 * g - 18.214 * b) / 255.0,
            ),
        }
    }

    /// Convert luma and chroma back into an eight bit red, green and blue
    /// triple.
    pub fn yuv_to_rgb(&self, y: f32, u: f32, v: f32) -> [u8; 3] {
        let (y, u, v) = if self.full_range {
            (y / 255.0, u / 255.0 - 0.5, v / 255.0 - 0.5)
        } else {
            (
                (y - 16.0) / 219.0,
                (u - 128.0) / 224.0,
                (v - 128.0) / 224.0,
            )
        };
        let r = y + 1.402 * v;
        let g = y - 0.344_136 * u - 0.714_136 * v;
        let b = y + 1.772 * u;
        let clamp = |value: f32| value.round().clamp(0.0, 255.0) as u8;
        [clamp(r * 255.0), clamp(g * 255.0), clamp(b * 255.0)]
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
        Some(other) => Err(format!("{key} must be a whole number, not {}", kind_of(other))),
    }
}

fn u32_field(input: &Value, key: &str, default: u32) -> R<u32> {
    let value = uint_field(input, key)?.unwrap_or(u64::from(default));
    u32::try_from(value).map_err(|_| format!("{key} exceeds the 32-bit field range"))
}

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
        Some(other) => Err(format!("{key} must be true or false, not {}", kind_of(other))),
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

fn rate_settings(input: &Value, config: &mut OverlayConfig) -> R<()> {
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
    rate_settings(input, &mut config)?;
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
        if !(0.0..=1.0).contains(&opacity) {
            return Err("text_opacity must be between 0 and 1".into());
        }
        config.text_opacity = opacity as f32;
    }
    if let Some(opacity) = number_field(input, "background_opacity")? {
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
        let source = path_field(input, "source")?
            .ok_or("The teleprompter overlay needs a source video to render over")?;
        if !source.is_file() {
            return Err(format!("The source {} does not exist", source.display()));
        }
        path_field(input, "output")?
            .ok_or("The teleprompter overlay needs an output path")?;
    }
    if action == "preview" {
        path_field(input, "output")?
            .ok_or("The teleprompter preview needs an output path")?;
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

fn metric(pixels: f64, field: &str) -> R<u32> {
    if !pixels.is_finite() || pixels <= 0.0 || pixels.round() > f64::from(u32::MAX) {
        return Err(format!("{field} produces an unrepresentable pixel size"));
    }
    Ok((pixels.round() as u32).max(1))
}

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
    let advance = cell_advance(font).max(1.0);
    let mut cells = 0.0f64;
    for character in line.chars() {
        cells += glyph_for(font, character)
            .map(|glyph| glyph.advance)
            .unwrap_or(advance);
    }
    ((cells / advance * f64::from(cell_width)).round() as u32).max(0)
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
    let GlyphCoverage::Bitmap { width: bits, height: rows, data } = &glyph.coverage else {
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
        let sy0 = (u64::from(ty) * rows / u64::from(cell_height)).min(rows - 1);
        let sy1 = ((u64::from(ty) + 1) * rows / u64::from(cell_height))
            .clamp(sy0 + 1, rows);
        for tx in 0..cell_width {
            let px = x + i64::from(tx);
            if px < 0 || px >= i64::from(picture_width) {
                continue;
            }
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
    let band_bottom = (origin_y + i64::from(layout.visible_height)).min(i64::from(picture_height));
    let row_width = picture_width as usize;
    let text_coverage =
        &mut text_coverage[band_top as usize * row_width..band_bottom as usize * row_width];
    let line_height = i64::from(layout.line_height);
    let advance = cell_advance(font).max(1.0);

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
    let first = (band_top - reading_y + scroll).div_euclid(line_height).max(0);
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
        // The prompter band runs the full width of the prompter area so the
        // script stays readable over a bright picture.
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
            let cells = glyph
                .map(|glyph| glyph.advance)
                .unwrap_or(advance);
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
                    origin_x + i64::from(layout.usable_width) - (cursor - origin_x)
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

/// Composite the coverage maps over a decoded picture.
#[allow(clippy::too_many_arguments)]
fn composite(
    y_plane: &mut [u8],
    u_plane: &mut [u8],
    v_plane: &mut [u8],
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
) {
    let (text_y, text_u, text_v) = space.rgb_to_yuv(text_color);
    let (band_y, band_u, band_v) = space.rgb_to_yuv(band_color);
    let width = (picture_width as usize).max(1);
    let height = (picture_height as usize).min(y_plane.len() / width);

    for row in 0..height {
        for column in 0..width {
            let index = row * width + column;
            let alpha_band = (band_alpha * f32::from(band_coverage[index]) / 255.0).clamp(0.0, 1.0);
            let alpha_text = (text_alpha * f32::from(text_coverage[index]) / 255.0).clamp(0.0, 1.0);
            if alpha_band <= 0.0 && alpha_text <= 0.0 {
                continue;
            }
            let mut luma = f32::from(y_plane[index]);
            luma = luma * (1.0 - alpha_band) + band_y * alpha_band;
            luma = luma * (1.0 - alpha_text) + text_y * alpha_text;
            y_plane[index] = luma.round().clamp(0.0, 255.0) as u8;
        }
    }

    if u_plane.is_empty() || v_plane.is_empty() {
        return;
    }
    let chroma_step_x = chroma_step_x.max(1) as usize;
    let chroma_step_y = chroma_step_y.max(1) as usize;
    let chroma_height = (picture_height as usize / chroma_step_y).max(1);
    let chroma_width = (u_plane.len() / chroma_height).max(1);
    for row in 0..chroma_height.min(v_plane.len() / chroma_width) {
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
            let alpha_band = (band_alpha * band_sum / count / 255.0).clamp(0.0, 1.0);
            let alpha_text = (text_alpha * text_sum / count / 255.0).clamp(0.0, 1.0);
            if alpha_band <= 0.0 && alpha_text <= 0.0 {
                continue;
            }
            let index = row * chroma_width as usize + column;
            let mut u = f32::from(u_plane[index]);
            u = u * (1.0 - alpha_band) + band_u * alpha_band;
            u = u * (1.0 - alpha_text) + text_u * alpha_text;
            u_plane[index] = u.round().clamp(0.0, 255.0) as u8;
            let mut v = f32::from(v_plane[index]);
            v = v * (1.0 - alpha_band) + band_v * alpha_band;
            v = v * (1.0 - alpha_text) + text_v * alpha_text;
            v_plane[index] = v.round().clamp(0.0, 255.0) as u8;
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
    _coverage_memory: crate::memory_budget::HostMemoryLease,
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
    fn new(config: &OverlayConfig, picture_width: u32, picture_height: u32) -> R<Self> {
        let font = script_font().ok_or("The script font is unavailable")?;
        let layout = layout_for(config, picture_width, picture_height)?;
        let bytes = picture_bytes(picture_width, picture_height, 2)?;
        let memory = crate::memory_budget::reserve_host_memory(bytes as u64, 0)?;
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
    #[allow(clippy::too_many_arguments)]
    fn apply(
        &mut self,
        config: &OverlayConfig,
        elapsed_ms: u64,
        y_plane: &mut [u8],
        u_plane: &mut [u8],
        v_plane: &mut [u8],
        chroma_step_x: u32,
        chroma_step_y: u32,
        space: ColorSpace,
    ) {
        self.draw(config, elapsed_ms);
        composite(
            y_plane,
            u_plane,
            v_plane,
            chroma_step_x,
            chroma_step_y,
            &self.text_coverage,
            &self.band_coverage,
            self.picture_width,
            self.picture_height,
            config.text_opacity,
            config.background_opacity,
            space,
            config.text_color,
            config.background_color,
        );
    }
}

/// The chroma geometry of a decoded picture: how many luma samples share one
/// chroma sample, worked out from the size of the chroma plane.
fn chroma_geometry(width: u32, height: u32, chroma_samples: usize) -> (u32, u32) {
    let luma = (width as usize).saturating_mul(height as usize);
    if chroma_samples == 0 || luma == 0 {
        return (1, 1);
    }
    // 4:4:4 keeps every sample, 4:2:2 halves the width, 4:2:0 halves both.
    if chroma_samples.saturating_mul(4) <= luma {
        (2, 2)
    } else if chroma_samples.saturating_mul(2) <= luma {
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
            let color = if checker { [24u8, 24, 28] } else { [40, 40, 46] };
            let (luma, chroma_u, chroma_v) = space.rgb_to_yuv(color);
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
            captured = Some((
                frame.width,
                frame.height,
                frame.y,
                frame.u,
                frame.v,
            ));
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
    let output = path_field(input, "output")?
        .ok_or("The teleprompter preview needs an output path")?;
    let source = path_field(input, "source")?;
    let at_ms = uint_field(input, "at_ms")?
        .unwrap_or_else(|| session.map_or(0, |s| s.elapsed_ms(now_ms())));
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
            _preview_memory = crate::memory_budget::reserve_host_memory(bytes as u64, 0)?;
            checkerboard(width, height, ColorSpace::default())
        }
    };
    if picture.width == 0 || picture.height == 0 {
        return Err("The preview picture size must be greater than zero".into());
    }
    let space = picture.space;
    let mut overlay = Overlay::new(config, picture.width, picture.height)?;
    let (chroma_step_x, chroma_step_y) = chroma_geometry(
        picture.width,
        picture.height,
        picture.u.len(),
    );
    overlay.apply(
        config,
        at_ms,
        &mut picture.y,
        &mut picture.u,
        &mut picture.v,
        chroma_step_x,
        chroma_step_y,
        space,
    );
    let frame = picture_to_frame(&picture, space, chroma_step_x, chroma_step_y)?;
    let bytes = crate::color_scopes::media::encode_png(&frame)?;
    let written = write_output(&output, &bytes)?;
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
    let cells = width.saturating_mul(height);
    let step_x = chroma_step_x.max(1) as usize;
    let step_y = chroma_step_y.max(1) as usize;
    let chroma_width = (width / step_x).max(1);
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
                (
                    f32::from(picture.u[chroma_index.min(picture.u.len() - 1)]),
                    f32::from(picture.v[chroma_index.min(picture.v.len() - 1)]),
                )
            };
            let color = space.yuv_to_rgb(f32::from(picture.y[index]), u, v);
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

/// Write bytes to the output path, refusing to clobber an existing file.
fn write_output(path: &Path, bytes: &[u8]) -> R<u64> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    let mut file = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(path)
        .map_err(|error| format!("Cannot write {}: {error}", path.display()))?;
    file.write_all(bytes)
        .map_err(|error| format!("Cannot write {}: {error}", path.display()))?;
    file.sync_all()
        .map_err(|error| format!("Cannot sync {}: {error}", path.display()))?;
    Ok(bytes.len() as u64)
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
    let quality = match uint_field(input, "quality")? {
        Some(value) if value <= 51 => Some(value as u8),
        Some(_) => return Err("quality must be between 0 and 51".into()),
        None => None,
    };
    let workers = match uint_field(input, "workers")? {
        Some(value) if value == 0 => None,
        Some(value) => Some(value as u32),
        None => None,
    };
    Ok(RenderOptions {
        source,
        output,
        quality,
        overwrite: bool_field(input, "overwrite")?.unwrap_or(false),
        duration_ms: uint_field(input, "duration_ms")?,
        workers,
        yolo: bool_field(input, "yolo")?.unwrap_or(false),
    })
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

/// A named session supplies the script and initial playhead. File export
/// advances on media time, independently of how fast the encoder runs.
fn render(input: &Value, config: &OverlayConfig, session: Option<&Session>) -> R<Value> {
    use crate::media_pipeline::mp4;
    use crate::media_pipeline::video_track;

    let options = render_options(input)?;
    if !options.source.is_file() {
        return Err(format!("The source {} does not exist", options.source.display()));
    }
    if options.output.exists() && !options.overwrite {
        return Err(format!(
            "The output {} already exists. Pass overwrite to replace it.",
            options.output.display()
        ));
    }
    let source_size = std::fs::metadata(&options.source)
        .map_err(|error| format!("Cannot read {}: {error}", options.source.display()))?
        .len();

    let file = std::fs::File::open(&options.source)
        .map_err(|error| format!("Cannot open {}: {error}", options.source.display()))?;
    let tracks = mp4::read_tracks(&options.source)
        .map_err(|error| format!("Cannot read {}: {error}", options.source.display()))?;
    let video = tracks
        .iter()
        .find(|track| track.handler == *b"vide")
        .ok_or("The source does not hold a video track")?;
    let audio = tracks
        .iter()
        .find(|track| track.handler == *b"soun")
        .cloned();
    let width = video.width;
    let height = video.height;
    if width == 0 || height == 0 {
        return Err("The source picture size is unknown".into());
    }
    let mut overlay = Overlay::new(config, width, height)?;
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
            if options.duration_ms.is_none() && frames > u64::from(u32::MAX) {
                return Err(
                    "The selected fps exceeds the MP4 sample count for this duration".into(),
                );
            }
        }
        (config.fps, config.fps_den)
    };
    let space = ColorSpace::from_track(video.matrix_coefficients, video.full_range, width);
    let mut encoder_config = crate::media_pipeline::h264::H264EncoderConfig::new_rational(
        width as usize,
        height as usize,
        clock,
        delta,
        config.bitrate_kbps,
    );
    let (fps_num, fps_den) = encoder_config.resolved_frame_rate();
    let nominal_fps = encoder_config.fps;
    if let Some(quality) = options.quality {
        encoder_config.rate_control =
            crate::media_pipeline::h264::RateControlMode::Crf { crf: quality };
        encoder_config.qp_min = 0;
        encoder_config.qp_max = 51;
    }
    encoder_config.color_primaries = video.color_primaries;
    encoder_config.transfer_characteristics = video.transfer_characteristics;
    encoder_config.matrix_coefficients = video.matrix_coefficients;
    encoder_config.full_range = space.full_range;

    let mut topology = crate::media_pipeline::active_topology(options.yolo);
    if let Some(workers) = options.workers {
        // An explicit worker count is honoured as asked; the pipeline bounds
        // it only by the work the frame actually carries.
        topology.default_workers = workers as usize;
    }
    let effective_workers = topology.default_workers.max(1);
    let workspace = crate::media_pipeline::h264::RealH264Encoder::streaming_working_bytes(
        &encoder_config,
        &topology,
    )?;
    let _encoder_memory = crate::memory_budget::BudgetLease::reserve(
        "teleprompter encoder",
        workspace,
        options.yolo,
    )?;
    let mut encoder = crate::media_pipeline::h264::RealH264Encoder::with_config(encoder_config);

    let staged = staged_path(&options.output);
    let mut writer = mp4::Mp4Writer::create_exclusive(
        &staged,
        width,
        height,
        nominal_fps,
        &crate::media_pipeline::types::MediaTags::default(),
        &[],
    )
    .map_err(|error| format!("Cannot create {}: {error}", staged.display()))?;
    writer.set_picture_rate(clock, delta)?;
    writer.set_video_config(encoder.avcc_record());

    let start_ms = session.map_or(0, |s| s.elapsed_ms(now_ms()));
    let paused = session.is_some_and(|s| s.state == "paused");
    let mut durations = Vec::new();
    let mut frames = 0u64;
    let mut source_video = file
        .try_clone()
        .map_err(|error| format!("Cannot read {}: {error}", options.source.display()))?;
    let limit = options.duration_ms;
    let render_result = video_track::stream_ordered_video_frames_from(
        &mut source_video,
        video,
        0,
        |index, mut frame| {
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
            let (chroma_step_x, chroma_step_y) = chroma_geometry(
                frame.width as u32,
                frame.height as u32,
                frame.u.len(),
            );
            while frames < end {
                let ticks = match source_time {
                    Some(time) if config.fps == 0 => time.pts,
                    _ => frames
                        .checked_mul(u64::from(delta))
                        .ok_or("Output timestamp overflow")?,
                };
                let pts_us = timestamp_us(ticks, clock)?;
                let elapsed_ms = (pts_us.saturating_add(500)) / 1000;
                if limit.is_some_and(|limit| elapsed_ms > limit) {
                    return Ok(false);
                }
                if frames >= u64::from(u32::MAX) {
                    return Err("The picture count exceeds the MP4 sample table".into());
                }
                if let Some(time) = source_time.filter(|_| config.fps == 0) {
                    durations.push(
                        u32::try_from(time.duration)
                            .map_err(|_| "Frame duration exceeds MP4 clock precision")?,
                    );
                }
                // Keep the unmodified source for any additional output instants.
                let mut copy;
                let picture = if frames + 1 < end {
                    copy = frame.clone();
                    &mut copy
                } else {
                    &mut frame
                };
                overlay.apply(
                    config,
                    if paused {
                        start_ms
                    } else {
                        start_ms.saturating_add(elapsed_ms)
                    },
                    &mut picture.y,
                    &mut picture.u,
                    &mut picture.v,
                    chroma_step_x,
                    chroma_step_y,
                    space,
                );
                let (encoded, _) = encoder.try_encode_yuv420p(
                    &topology,
                    &picture.y,
                    &picture.u,
                    &picture.v,
                    pts_us,
                    frames == 0,
                )?;
                writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
                frames += 1;
            }
            Ok(true)
        },
    );
    if let Err(error) = render_result {
        let _ = std::fs::remove_file(&staged);
        return Err(error);
    }
    if frames == 0 {
        let _ = std::fs::remove_file(&staged);
        return Err("The source does not hold a decodable picture".into());
    }
    if durations.iter().any(|&duration| duration != delta) {
        writer.set_video_durations_budgeted(&durations, options.yolo)?;
    }

    // The original sound rides along untouched, so the rendered video keeps
    // the audio of the input exactly.
    let mut audio_samples = 0u64;
    if let Some(audio) = audio {
        let mut audio_file = file
            .try_clone()
            .map_err(|error| format!("Cannot read {}: {error}", options.source.display()))?;
        let spec = audio_track_spec(&audio)?;
        let track = writer.add_audio(spec);
        writer.set_audio_frame_samples(track, audio.sample_delta.max(1));
        for index in 0..audio.sizes.len() {
            let sample = mp4::read_sample(&mut audio_file, &audio, index)
                .map_err(|error| format!("Cannot read the audio sample: {error}"))?;
            writer.write_audio_sample(track, &sample)?;
            audio_samples += 1;
        }
    }

    writer
        .finish()
        .map_err(|error| format!("Cannot finish {}: {error}", staged.display()))?;
    publish(&staged, &options.output, options.overwrite)?;

    let source_size_after = std::fs::metadata(&options.source)
        .map(|meta| meta.len())
        .unwrap_or(source_size);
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
        "frames": frames,
        "audio_samples": audio_samples,
        "workers": effective_workers,
        "source_bytes": source_size,
        "source_unchanged": source_size == source_size_after,
        "bytes": std::fs::metadata(&options.output).map(|meta| meta.len()).unwrap_or(0),
    }))
}

/// Describe the source audio track so the encoded sound keeps its format.
fn audio_track_spec(audio: &crate::media_pipeline::mp4::Mp4Track) -> R<crate::media_pipeline::mp4::AudioTrackSpec> {
    use crate::media_pipeline::mp4::AudioTrackSpec;
    let name = if audio.name.is_empty() {
        "Sound 1".to_owned()
    } else {
        audio.name.clone()
    };
    let language = audio.language;
    if audio.is_ac3 {
        return Ok(AudioTrackSpec::ac3(
            name,
            language,
            audio.sample_rate,
            audio.channels,
        ));
    }
    if !audio.alac_cookie.is_empty() {
        return Ok(AudioTrackSpec::alac(
            name,
            language,
            audio.sample_rate,
            audio.channels,
            audio.alac_cookie.clone(),
        ));
    }
    if let Some(pcm) = audio.pcm {
        return Ok(AudioTrackSpec::pcm(
            name,
            language,
            audio.sample_rate,
            audio.channels,
            pcm.depth,
        ));
    }
    Ok(AudioTrackSpec::aac(
        name,
        language,
        audio.sample_rate,
        audio.channels,
        audio.audio_specific_config,
    ))
}

/// A scratch path beside the output that the finished file is published from.
fn staged_path(target: &Path) -> PathBuf {
    let mut nonce = [0u8; 16];
    let _ = getrandom::fill(&mut nonce);
    target.with_file_name(format!(
        ".teleprompter-{}.part",
        u128::from_ne_bytes(nonce)
    ))
}

/// Publish a finished scratch file at the requested path.
fn publish(staged: &Path, target: &Path, overwrite: bool) -> R<()> {
    if target.exists() && !overwrite {
        let _ = std::fs::remove_file(staged);
        return Err(format!("The output {} already exists", target.display()));
    }
    if let Some(parent) = target.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            std::fs::create_dir_all(parent)
                .map_err(|error| format!("Cannot create {}: {error}", parent.display()))?;
        }
    }
    std::fs::rename(staged, target).map_err(|error| {
        let _ = std::fs::remove_file(staged);
        format!("Cannot publish {}: {error}", target.display())
    })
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

/// Replace one whole frame or session so readers never see a partial write.
fn replace_file(path: &Path, bytes: &[u8]) -> R<()> {
    let staged = staged_path(path);
    if let Err(error) = write_output(&staged, bytes) {
        let _ = std::fs::remove_file(staged);
        return Err(error);
    }
    publish(&staged, path, true)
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
        let overlay = Overlay::new(&session.config, session.width, session.height)?;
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
pub fn operation(input: &Value) -> R<Value> {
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
                    rate_settings(input, &mut config)?;
                    config
                }
                None => config_from_request(input)?,
            };
            if action == "preview" {
                preview(input, &config, session.as_ref())
            } else {
                render(input, &config, session.as_ref())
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
    fn the_script_wraps_to_the_prompter_width() {
        let config = config_with("the quick brown fox jumps over the lazy dog again and again");
        let layout = layout_for(&config, 640, 480).unwrap();
        assert!(layout.lines.len() > 1);
        for line in &layout.lines {
            assert!(line.chars().count() * layout.cell_width as usize <= layout.usable_width as usize);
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
        draw_script(
            &config,
            &layout,
            &font,
            640,
            360,
            0,
            &mut text,
            &mut band,
        );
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
            .find(|row| text[row * 640..(row + 1) * 640].iter().any(|value| *value > 0))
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
        draw_script(
            &config,
            &layout,
            &font,
            640,
            360,
            0,
            &mut text,
            &mut band,
        );
        let row_at = |map: &[u8]| {
            (0..360)
                .find(|row| map[row * 640..(row + 1) * 640].iter().any(|value| *value > 0))
                .unwrap_or(usize::MAX)
        };
        let before = row_at(&text);
        text.iter_mut().for_each(|value| *value = 0);
        band.iter_mut().for_each(|value| *value = 0);
        draw_script(
            &config,
            &layout,
            &font,
            640,
            360,
            1_000,
            &mut text,
            &mut band,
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
        let at_period =
            layout.scroll_pixels(&config, (period / config.speed * 1000.0) as u64);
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
        let wide = ColorSpace::from_track(Some(1), Some(false), 1920);
        let narrow = ColorSpace::from_track(Some(6), Some(false), 640);
        assert_eq!(wide.matrix, 1);
        assert_eq!(narrow.matrix, 6);
        let (y, u, v) = wide.rgb_to_yuv([255, 255, 255]);
        assert!((y - 235.0).abs() < 1.0);
        assert!((u - 128.0).abs() < 1.0);
        assert!((v - 128.0).abs() < 1.0);
        let round_trip = wide.yuv_to_rgb(y, u, v);
        assert!(round_trip.iter().all(|value| *value >= 250));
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
        let directory = std::env::temp_dir().join(format!(
            "teleprompter-session-{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&directory);
        let previous = std::env::var_os("DISC_LIBRARY_DATA");
        std::env::set_var("DISC_LIBRARY_DATA", &directory);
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
        match previous {
            Some(value) => std::env::set_var("DISC_LIBRARY_DATA", value),
            None => std::env::remove_var("DISC_LIBRARY_DATA"),
        }
        let _ = std::fs::remove_dir_all(&directory);
    }
}
