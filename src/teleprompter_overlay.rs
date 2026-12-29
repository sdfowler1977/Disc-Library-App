//! Teleprompter overlay: a script of text that scrolls up over a picture.
//!
//! The module owns one feature end to end. It lays a script out into lines,
//! scrolls the lines past a fixed reading line at a configurable speed, and
//! composites the result over a decoded picture. The overlay can be burned
//! into a new video that keeps the original audio, timing and resolution, or
//! previewed as a still picture, or driven as a live session that can be
//! started, paused, resumed and restarted while a capture is running.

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

/// Directory under the data home that holds the live sessions.
const SESSION_DIR: &str = "teleprompter-sessions";

/// One request field's value, kept as plain data so the same configuration
/// serves the CLI, the served RPC and the native UI.
#[derive(Clone, Debug, Serialize, Deserialize)]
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
        i64::from(self.origin_y) + i64::from(self.visible_height) - i64::from(self.line_height)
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
    /// One of `running`, `paused` or `stopped`.
    pub state: String,
    /// Milliseconds the script has been scrolling for.
    pub elapsed_ms: u64,
    /// Wall clock milliseconds when the current run segment began.
    pub started_at_ms: u64,
    /// Wall clock milliseconds when the session was last written.
    pub updated_at_ms: u64,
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
    if trimmed.len() != 6 && trimmed.len() != 8 {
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
    if let Some(size) = uint_field(input, "font_size")? {
        if size == 0 || size > u64::from(u32::MAX) {
            return Err("font_size must be a whole number of glyph rows".into());
        }
        config.font_size = size as u32;
    }
    if let Some(spacing) = number_field(input, "line_spacing")? {
        if !spacing.is_finite() || spacing <= 0.0 {
            return Err("line_spacing must be a positive number of glyph heights".into());
        }
        config.line_spacing = spacing as f32;
    }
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
    for key in [
        "margin_left",
        "margin_right",
        "margin_top",
        "margin_bottom",
    ] {
        let Some(value) = uint_field(input, key)? else {
            continue;
        };
        if value > 8192 {
            return Err(format!("{key} must be 8192 pixels or less"));
        }
        let value = value as u32;
        match key {
            "margin_left" => config.margin_left = value,
            "margin_right" => config.margin_right = value,
            "margin_top" => config.margin_top = value,
            _ => config.margin_bottom = value,
        }
    }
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
        "pause" | "resume" | "restart" | "status" | "stop"
    ) {
        path_field(input, "session")?
            .ok_or("The teleprompter session needs a session name")?;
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
    let cell_width = ((advance * f64::from(config.font_size)).round() as u32).max(1);
    let cell_height = (config.font_size * 7).max(1);
    let line_height =
        ((f64::from(cell_height) * f64::from(config.line_spacing)).round() as u32).max(1);
    if cell_width > usable_width || cell_height > visible_height {
        return Err(format!(
            "A glyph of {} by {} pixels does not fit the {usable_width} by {visible_height} pixel prompter area. Use a smaller font size or smaller margins.",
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
    let band_bottom = origin_y + i64::from(layout.visible_height);
    let line_height = i64::from(layout.line_height);
    let advance = cell_advance(font).max(1.0);

    // Line `i` sits at `reading_y + i * line_height - scroll` and reaches into
    // the prompter area while its top is above the bottom of the area and its
    // bottom is below the top of it.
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
            let row = py as usize * picture_width as usize;
            for px in origin_x..origin_x + i64::from(layout.usable_width) {
                if px < 0 || px >= i64::from(picture_width) {
                    continue;
                }
                band_coverage[row + px as usize] = 255;
            }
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
            let glyph_width = layout.cell_width;
            if let Some(glyph) = glyph {
                let draw_x = if config.mirror {
                    origin_x + i64::from(layout.usable_width) - (cursor - origin_x)
                        - i64::from(glyph_width)
                } else {
                    cursor
                };
                stamp_glyph(
                    glyph,
                    draw_x,
                    top,
                    glyph_width,
                    layout.cell_height,
                    config.mirror,
                    text_coverage,
                    picture_width,
                    picture_height,
                );
            } else {
                // A character the built-in font does not carry is drawn as a
                // hollow box so the operator can see that something is there.
                draw_missing_glyph(
                    cursor,
                    top,
                    glyph_width,
                    layout.cell_height,
                    config.mirror,
                    origin_x,
                    layout.usable_width,
                    text_coverage,
                    picture_width,
                    picture_height,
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
}

impl Overlay {
    fn new(config: &OverlayConfig, picture_width: u32, picture_height: u32) -> R<Self> {
        let font = script_font().ok_or("The script font is unavailable")?;
        let layout = layout_for(config, picture_width, picture_height)?;
        let cells = (picture_width as usize).saturating_mul(picture_height as usize);
        Ok(Self {
            layout,
            font,
            text_coverage: vec![0u8; cells],
            band_coverage: vec![0u8; cells],
            picture_width,
            picture_height,
        })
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
        for value in self.text_coverage.iter_mut() {
            *value = 0;
        }
        for value in self.band_coverage.iter_mut() {
            *value = 0;
        }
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
fn preview(input: &Value, config: &OverlayConfig) -> R<Value> {
    let output = path_field(input, "output")?
        .ok_or("The teleprompter preview needs an output path")?;
    let source = path_field(input, "source")?;
    let at_ms = uint_field(input, "at_ms")?.unwrap_or(0);
    let mut picture = match &source {
        Some(source) => {
            if !source.is_file() {
                return Err(format!("The source {} does not exist", source.display()));
            }
            first_frame(source)?
        }
        None => {
            let width = uint_field(input, "width")?
                .unwrap_or(u64::from(DEFAULT_PICTURE_WIDTH)) as u32;
            let height = uint_field(input, "height")?
                .unwrap_or(u64::from(DEFAULT_PICTURE_HEIGHT)) as u32;
            if width == 0 || height == 0 {
                return Err("The preview picture size must be greater than zero".into());
            }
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
    bitrate_kbps: u32,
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
    let output = path_field(input, "output")?
        .ok_or("The teleprompter overlay needs an output path")?;
    let bitrate_kbps = uint_field(input, "bitrate_kbps")?
        .unwrap_or(8_000)
        .clamp(64, 200_000) as u32;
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
        bitrate_kbps,
        quality,
        overwrite: bool_field(input, "overwrite")?.unwrap_or(false),
        duration_ms: uint_field(input, "duration_ms")?,
        workers,
        yolo: bool_field(input, "yolo")?.unwrap_or(false),
    })
}

/// Burn the prompter into a new video that keeps the original audio, timing
/// and resolution.
fn render(input: &Value, config: &OverlayConfig) -> R<Value> {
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
    let fps = if video.timescale > 0 && video.duration_ticks > 0 {
        let frames = video.sizes.len() as u64;
        let rate = (frames * u64::from(video.timescale)) / video.duration_ticks;
        rate.clamp(1, 240) as u32
    } else {
        30
    };
    let space = ColorSpace::from_track(video.matrix_coefficients, video.full_range, width);
    let frame_duration_ms = 1000.0 / f64::from(fps);

    let mut encoder_config = crate::media_pipeline::h264::H264EncoderConfig::new(
        width as usize,
        height as usize,
        fps,
        options.bitrate_kbps,
    );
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
    let mut encoder = crate::media_pipeline::h264::RealH264Encoder::with_config(encoder_config);

    let staged = staged_path(&options.output);
    let mut writer = mp4::Mp4Writer::create_exclusive(
        &staged,
        width,
        height,
        fps,
        &crate::media_pipeline::types::MediaTags::default(),
        &[],
    )
    .map_err(|error| format!("Cannot create {}: {error}", staged.display()))?;
    writer.set_picture_rate(fps, 1)?;
    writer.set_video_config(encoder.avcc_record());

    let mut overlay = Overlay::new(config, width, height)?;
    let mut frames = 0u64;
    let mut source_video = file
        .try_clone()
        .map_err(|error| format!("Cannot read {}: {error}", options.source.display()))?;
    let video = tracks
        .iter()
        .find(|track| track.handler == *b"vide")
        .ok_or("The source does not hold a video track")?;
    let limit = options.duration_ms;
    let render_result = video_track::stream_ordered_video_frames_from(
        &mut source_video,
        video,
        0,
        |index, mut frame| {
            let elapsed_ms = (index as f64 * frame_duration_ms).round() as u64;
            if let Some(limit) = limit {
                if elapsed_ms > limit {
                    return Ok(false);
                }
            }
            let (chroma_step_x, chroma_step_y) = chroma_geometry(
                frame.width as u32,
                frame.height as u32,
                frame.u.len(),
            );
            overlay.apply(
                config,
                elapsed_ms,
                &mut frame.y,
                &mut frame.u,
                &mut frame.v,
                chroma_step_x,
                chroma_step_y,
                space,
            );
            let (encoded, _receipt) = encoder.encode_yuv420p(
                &topology,
                &frame.y,
                &frame.u,
                &frame.v,
                elapsed_ms.saturating_mul(1_000),
                index == 0,
            );
            writer.write_video_sample(&encoded.avcc_sample, encoded.keyframe)?;
            frames += 1;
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
        "fps": fps,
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

/// Read a session file.
fn read_session(id: &str) -> R<Session> {
    let path = session_path(id);
    let body = std::fs::read_to_string(&path)
        .map_err(|error| format!("Cannot read the session {}: {error}", path.display()))?;
    serde_json::from_str(&body).map_err(|error| format!("Cannot read the session: {error}"))
}

/// Write a session file.
fn write_session(session: &Session) -> R<()> {
    let directory = session_dir();
    std::fs::create_dir_all(&directory)
        .map_err(|error| format!("Cannot create {}: {error}", directory.display()))?;
    let path = session_path(&session.id);
    let body = serde_json::to_string_pretty(session)
        .map_err(|error| format!("Cannot write the session: {error}"))?;
    std::fs::write(&path, body)
        .map_err(|error| format!("Cannot write {}: {error}", path.display()))?;
    Ok(())
}

/// Report a session as plain JSON.
fn session_json(session: &Session, now: u64) -> Value {
    json!({
        "session": session.id,
        "state": session.state,
        "elapsed_ms": session.elapsed_ms(now),
        "config": session.config.to_json(),
    })
}

/// Drive a live scrolling session.
fn playback(input: &Value, action: &str, config: &OverlayConfig) -> R<Value> {
    let id = path_field(input, "session")?
        .ok_or("The teleprompter session needs a session name")?
        .display()
        .to_string();
    if id.contains('/') || id.contains('\\') || id.contains("..") {
        return Err("The session name must not contain a path separator".into());
    }
    let now = now_ms();
    match action {
        "start" => {
            let session = Session {
                id: id.clone(),
                config: config.clone(),
                state: "running".to_owned(),
                elapsed_ms: 0,
                started_at_ms: now,
                updated_at_ms: now,
            };
            write_session(&session)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "start",
                "session": session_json(&session, now),
            }))
        }
        "pause" => {
            let mut session = read_session(&id)?;
            if session.state == "running" {
                session.elapsed_ms = session.elapsed_ms(now);
                session.state = "paused".to_owned();
            }
            session.updated_at_ms = now;
            write_session(&session)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "pause",
                "session": session_json(&session, now),
            }))
        }
        "resume" => {
            let mut session = read_session(&id)?;
            if session.state == "paused" {
                session.started_at_ms = now;
                session.state = "running".to_owned();
            }
            session.updated_at_ms = now;
            write_session(&session)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "resume",
                "session": session_json(&session, now),
            }))
        }
        "restart" => {
            let mut session = read_session(&id)?;
            session.elapsed_ms = 0;
            session.started_at_ms = now;
            session.state = "running".to_owned();
            session.updated_at_ms = now;
            write_session(&session)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "restart",
                "session": session_json(&session, now),
            }))
        }
        "status" => {
            let session = read_session(&id)?;
            Ok(json!({
                "operation": OPERATION,
                "action": "status",
                "session": session_json(&session, now),
            }))
        }
        "stop" => {
            let path = session_path(&id);
            let existed = path.exists();
            if existed {
                std::fs::remove_file(&path)
                    .map_err(|error| format!("Cannot remove {}: {error}", path.display()))?;
            }
            Ok(json!({
                "operation": OPERATION,
                "action": "stop",
                "session": id,
                "stopped": existed,
            }))
        }
        _ => Err(format!("Unknown teleprompter action {action:?}")),
    }
}

/// Run the operation.
pub fn operation(input: &Value) -> R<Value> {
    let action = validate_request(input)?;
    let config = config_from_request(input)?;
    match action.as_str() {
        "report" => report(&config),
        "preview" => preview(input, &config),
        "render" => render(input, &config),
        other => playback(input, other, &config),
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
        });
        let config = config_from_request(&request).unwrap();
        assert_eq!(config.speed, 5_000.0);
        assert_eq!(config.font_size, 120);
        assert_eq!(config.line_spacing, 12.0);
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
