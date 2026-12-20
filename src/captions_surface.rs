//! The captions surface: the command line, the served tools and the window
//! that drive the caption engine.
//!
//! One request describes the work and one function carries it out. The
//! command line, the served tools and the window all build the same request
//! and hand it to the same function, so the window shows what the command
//! line does and the served tool reports what the window wrote.
//!
//! Three document formats are read and written: SubRip, WebVTT and
//! Advanced SubStation Alpha. Closed captions are read out of real media:
//! the program stream is walked, the video packets are scanned for the
//! user data that carries caption bytes, and those bytes are decoded by the
//! engine's own decoders.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::captions_engine::{
    conform_track, decode_cea608, decode_cea708, find_overlaps, layout_cues, parse_ass, parse_srt,
    parse_vtt, resolve_overlaps, shift_track, snap_track, sort_cues, write_srt, write_vtt,
    AssDocument, Cue, FrameRate, LayoutSettings, OverlapPolicy,
};
use crate::disc::R;

/// The document format a caption file is written in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CaptionFormat {
    /// SubRip, with `HH:MM:SS,mmm` timestamps.
    Srt,
    /// WebVTT, with `HH:MM:SS.mmm` timestamps.
    Vtt,
    /// Advanced SubStation Alpha, with centisecond timestamps.
    Ass,
}

impl CaptionFormat {
    /// The name the command line and the served tool use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Srt => "srt",
            Self::Vtt => "vtt",
            Self::Ass => "ass",
        }
    }

    /// The name the command line and the served tool use.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "srt" | "subrip" => Ok(Self::Srt),
            "vtt" | "webvtt" => Ok(Self::Vtt),
            "ass" | "ssa" => Ok(Self::Ass),
            other => Err(format!(
                "unknown caption format {other:?}, expected srt, vtt or ass"
            )),
        }
    }

    /// The format a file name asks for, when the name says one.
    pub fn from_path(path: &Path) -> Option<Self> {
        let ext = path.extension()?.to_string_lossy().to_ascii_lowercase();
        match ext.as_str() {
            "srt" => Some(Self::Srt),
            "vtt" | "webvtt" => Some(Self::Vtt),
            "ass" | "ssa" => Some(Self::Ass),
            _ => None,
        }
    }

    /// The format a document reads as, judged by what it holds.
    pub fn detect(text: &str) -> Self {
        let head = text.trim_start();
        if head.starts_with("WEBVTT") {
            return Self::Vtt;
        }
        let mut lines = text.lines();
        while let Some(line) = lines.next() {
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            if trimmed.starts_with('[') {
                return Self::Ass;
            }
            break;
        }
        Self::Srt
    }
}

/// How overlapping cues are resolved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OverlapChoice {
    /// Trim the earlier cue's end to the later cue's start.
    Trim,
    /// Merge every overlapping run into one cue.
    Merge,
    /// The later cue takes the screen.
    Drop,
}

impl OverlapChoice {
    /// The name the command line and the served tool use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Trim => "trim",
            Self::Merge => "merge",
            Self::Drop => "drop",
        }
    }

    /// The name the command line and the served tool use.
    pub fn parse(name: &str) -> R<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "trim" => Ok(Self::Trim),
            "merge" => Ok(Self::Merge),
            "drop" => Ok(Self::Drop),
            other => Err(format!(
                "unknown overlap rule {other:?}, expected trim, merge or drop"
            )),
        }
    }

    /// The rule the engine applies.
    pub fn policy(self) -> OverlapPolicy {
        match self {
            Self::Trim => OverlapPolicy::Trim,
            Self::Merge => OverlapPolicy::Merge,
            Self::Drop => OverlapPolicy::Drop,
        }
    }
}

/// The geometry and typography a layout pass uses.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayoutRequest {
    /// The width of the frame the captions are drawn in.
    pub frame_width: u32,
    /// The height of the frame the captions are drawn in.
    pub frame_height: u32,
    /// The margin on the left and the right, in pixels.
    pub margin_x: u32,
    /// The margin at the top and the bottom, in pixels.
    pub margin_y: u32,
    /// The size of the type, in pixels.
    pub font_size: u32,
    /// The average glyph width as a fraction of the type size.
    pub char_width_ratio: f32,
    /// The line height as a multiple of the type size.
    pub line_spacing: f32,
    /// The characters-per-second budget; zero means unlimited.
    pub max_cps: f32,
}

impl Default for LayoutRequest {
    fn default() -> Self {
        Self {
            frame_width: 1_920,
            frame_height: 1_080,
            margin_x: 96,
            margin_y: 54,
            font_size: 48,
            char_width_ratio: 0.5,
            line_spacing: 1.2,
            max_cps: 0.0,
        }
    }
}

impl LayoutRequest {
    /// The settings the engine lays the cues out with.
    pub fn settings(&self) -> R<LayoutSettings> {
        LayoutSettings::new(
            self.frame_width,
            self.frame_height,
            self.margin_x,
            self.margin_y,
            self.font_size,
            self.char_width_ratio,
            self.line_spacing,
            self.max_cps,
        )
    }

    /// Build the request from a written specification: the frame size, the
    /// two margins and the type size, separated by colons.
    pub fn parse(text: &str) -> R<Self> {
        let parts: Vec<&str> = text.split(':').collect();
        if parts.len() < 4 {
            return Err(
                "the layout needs the frame size, the two margins and the type size".to_string()
            );
        }
        let (width, height) = parts[0]
            .trim()
            .split_once(['x', 'X'])
            .ok_or_else(|| "the frame size needs a width and a height".to_string())?;
        let mut request = LayoutRequest {
            frame_width: width
                .trim()
                .parse::<u32>()
                .map_err(|_| "the frame width needs to be a whole number".to_string())?,
            frame_height: height
                .trim()
                .parse::<u32>()
                .map_err(|_| "the frame height needs to be a whole number".to_string())?,
            margin_x: parts[1]
                .trim()
                .parse::<u32>()
                .map_err(|_| "the side margin needs to be a whole number".to_string())?,
            margin_y: parts[2]
                .trim()
                .parse::<u32>()
                .map_err(|_| "the top margin needs to be a whole number".to_string())?,
            font_size: parts[3]
                .trim()
                .parse::<u32>()
                .map_err(|_| "the type size needs to be a whole number".to_string())?,
            ..LayoutRequest::default()
        };
        if parts.len() > 4 {
            request.char_width_ratio = parts[4]
                .trim()
                .parse::<f32>()
                .map_err(|_| "the glyph width needs to be a number".to_string())?;
        }
        if parts.len() > 5 {
            request.line_spacing = parts[5]
                .trim()
                .parse::<f32>()
                .map_err(|_| "the line spacing needs to be a number".to_string())?;
        }
        if parts.len() > 6 {
            request.max_cps = parts[6]
                .trim()
                .parse::<f32>()
                .map_err(|_| "the reading budget needs to be a number".to_string())?;
        }
        Ok(request)
    }
}

/// Which closed captions are read out of the media.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExtractKind {
    /// The line-608 captions carried in the analog fields.
    Eia608,
    /// The digital captions carried in the service blocks.
    Dtvcc,
}

impl ExtractKind {
    /// The name the command line and the served tool use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Eia608 => "eia608",
            Self::Dtvcc => "dtvcc",
        }
    }
}

/// The work the captions surface carries out.
#[derive(Clone, Debug)]
pub struct CaptionRequest {
    /// The caption file that is read.
    pub input: Option<PathBuf>,
    /// The file the captions are written to.
    pub output: Option<PathBuf>,
    /// The format the captions are written in.
    pub format: Option<CaptionFormat>,
    /// How far the timings move, in milliseconds.
    pub shift_ms: Option<i64>,
    /// The rate the timings are read at.
    pub from_rate: Option<FrameRate>,
    /// The rate the timings are written at.
    pub to_rate: Option<FrameRate>,
    /// Whether the timings are conformed to the rate the settings hold.
    pub conform: bool,
    /// How overlapping cues are resolved.
    pub overlap: Option<OverlapChoice>,
    /// The layout the cues are measured against.
    pub layout: Option<LayoutRequest>,
    /// Whether the cues are measured against the layout the settings hold.
    pub layout_pass: bool,
    /// The style name the written ASS document carries.
    pub style: String,
    /// The media the closed captions are read out of.
    pub media: Option<PathBuf>,
    /// Which closed captions are read.
    pub extract: Option<ExtractKind>,
    /// The channel the analog captions are read from.
    pub channel: u8,
    /// The service the digital captions are read from.
    pub service: u8,
}

impl Default for CaptionRequest {
    fn default() -> Self {
        Self {
            input: None,
            output: None,
            format: None,
            shift_ms: None,
            from_rate: None,
            to_rate: None,
            conform: false,
            overlap: None,
            layout: None,
            layout_pass: false,
            style: "Default".to_string(),
            media: None,
            extract: None,
            channel: 1,
            service: 1,
        }
    }
}

/// The cues of a document, read in the format the document holds.
pub fn parse_document(text: &str, format: CaptionFormat) -> R<Vec<Cue>> {
    match format {
        CaptionFormat::Srt => parse_srt(text),
        CaptionFormat::Vtt => parse_vtt(text),
        CaptionFormat::Ass => Ok(parse_ass(text)?.to_cues()),
    }
}

/// The document the cues are written into.
pub fn write_document(cues: &[Cue], format: CaptionFormat, style: &str) -> String {
    match format {
        CaptionFormat::Srt => write_srt(cues),
        CaptionFormat::Vtt => write_vtt(cues),
        CaptionFormat::Ass => AssDocument::from_cues(cues, style).write(),
    }
}

/// Read the caption file and report what it holds.
fn read_cues(request: &CaptionRequest) -> R<(Vec<Cue>, CaptionFormat, Option<Value>)> {
    let path = request
        .input
        .as_ref()
        .ok_or("the request names no caption file to read")?;
    let text = fs::read_to_string(path).map_err(|error| format!("{}: {error}", path.display()))?;
    // The format the source is read in is the one the file holds; the
    // requested format is the one the result is written in.
    let format = CaptionFormat::from_path(path).unwrap_or_else(|| CaptionFormat::detect(&text));
    let mut cues = parse_document(&text, format)?;
    // A document may hold its cues in any order; the work that follows reads
    // them in the order they are shown.
    sort_cues(&mut cues);
    let header = match format {
        CaptionFormat::Ass => {
            let document = parse_ass(&text)?;
            Some(json!({
                "title": document
                    .header_sections
                    .iter()
                    .find(|section| section.name.eq_ignore_ascii_case("script info"))
                    .and_then(|section| section.get("Title"))
                    .unwrap_or_default(),
                "sections": document
                    .header_sections
                    .iter()
                    .map(|section| section.name.clone())
                    .collect::<Vec<_>>(),
                "styles": document.styles.len(),
            }))
        }
        _ => None,
    };
    Ok((cues, format, header))
}

/// Carry out the work and report what happened.
pub fn run(request: &CaptionRequest) -> R<Value> {
    let mut report = json!({});

    // The settings the caller did not name are read from the layers: the
    // command line, the environment, the settings file and the window.
    let sources = crate::feature_settings::Sources::load();
    let mut settings_report = json!({});

    let (mut cues, source_format, header) = match request.input.as_ref() {
        Some(_) => read_cues(request)?,
        None => (Vec::new(), request.format.unwrap_or(CaptionFormat::Srt), None),
    };
    report["source_format"] = json!(source_format.name());
    report["source_cues"] = json!(cues.len());
    if let Some(header) = header {
        report["source_header"] = header;
    }

    if let Some(media) = request.media.as_ref() {
        let kind = request.extract.unwrap_or(ExtractKind::Eia608);
        let extracted = extract_from_media(media, kind, request.channel, request.service)?;
        if request.input.is_none() {
            cues = extracted_cues(&extracted, kind);
            report["source_cues"] = json!(cues.len());
        }
        report["extracted"] = extracted;
    }

    if let Some(offset) = request.shift_ms {
        cues = shift_track(&cues, offset);
        report["shift_ms"] = json!(offset);
    }

    // The rate the timings are conformed to: the one the caller named, or the
    // one the settings hold.
    let mut to_rate = request.to_rate;
    if to_rate.is_none() && (request.conform || request.from_rate.is_some()) {
        let setting = sources.text_checked(
            crate::settings_registry::CAPTIONS_FRAME_RATE_KEY,
            None,
            &|label| FrameRate::from_label(label).is_some(),
        );
        if let Some(rate) = FrameRate::from_label(&setting.value) {
            settings_report["frame_rate"] = json!({
                "value": rate.label(),
                "layer": setting.layer.name(),
            });
            to_rate = Some(rate);
        }
    }

    if let Some(to) = to_rate {
        match request.from_rate {
            // The rate the cues were timed on is known: the same frame of the
            // source timeline is timed on the timeline they are conformed to.
            Some(from) => {
                cues = conform_track(&cues, from, to);
                report["from_rate"] = json!(from.label());
                report["from_frames_per_second"] = json!(from.frames_per_second());
                report["from_rate_fraction"] =
                    json!(format!("{}/{}", from.numerator(), from.denominator()));
            }
            // The rate the cues were timed on is not known: the timings are
            // moved onto the frames of the rate they are conformed to.
            None => {
                cues = snap_track(&cues, to);
                report["snapped_to_frame_grid"] = json!(true);
            }
        }
        report["to_rate"] = json!(to.label());
        report["to_frames_per_second"] = json!(to.frames_per_second());
        report["seconds_per_frame"] = json!(to.seconds_per_frame());
        report["to_rate_fraction"] = json!(format!("{}/{}", to.numerator(), to.denominator()));
    }

    let overlaps = find_overlaps(&cues);
    report["overlaps"] = json!(overlaps.len());
    if let Some(rule) = request.overlap {
        cues = resolve_overlaps(&cues, rule.policy());
        report["overlap_rule"] = json!(rule.name());
        report["overlaps_left"] = json!(find_overlaps(&cues).len());
    }

    // The layout the cues are measured against: the one the caller named, or
    // the one the settings hold.
    let mut layout = request.layout;
    if layout.is_none() && request.layout_pass {
        let setting = sources.text(crate::settings_registry::CAPTIONS_LAYOUT_KEY, None);
        layout = Some(LayoutRequest::parse(&setting.value)?);
        settings_report["layout"] = json!({
            "value": setting.value,
            "layer": setting.layer.name(),
        });
    }
    if let Some(layout) = layout {
        let settings = layout.settings()?;
        let laid_out = layout_cues(&cues, &settings);
        report["layout"] = json!({
            "frame_width": layout.frame_width,
            "frame_height": layout.frame_height,
            "safe_area": {
                "x": settings.safe_area().x,
                "y": settings.safe_area().y,
                "width": settings.safe_area().width,
                "height": settings.safe_area().height,
            },
            "max_chars_per_line": settings.max_chars_per_line(),
            "cues": laid_out
                .iter()
                .map(|cue| json!({
                    "index": cue.index,
                    "lines": cue.lines,
                    "fits_safe_area": cue.fits_safe_area,
                    "within_reading_budget": cue.cps_within_limit,
                }))
                .collect::<Vec<_>>(),
        });
    }

    // The format the captions are written in: the one the caller named, or
    // the one the settings hold. The name of the output file and the format
    // of the source are the last words, so a file that is written in the
    // format its name asks for is still written in that format.
    let target = match request.format {
        Some(format) => format,
        None => {
            let setting = sources.text_checked(
                crate::settings_registry::CAPTIONS_FORMAT_KEY,
                None,
                &|name| {
                    matches!(
                        name.trim().to_ascii_lowercase().as_str(),
                        "srt" | "vtt" | "ass"
                    )
                },
            );
            if setting.layer != crate::feature_settings::Layer::Default {
                settings_report["format"] = json!({
                    "value": setting.value,
                    "layer": setting.layer.name(),
                });
                CaptionFormat::parse(&setting.value)?
            } else {
                request
                    .output
                    .as_ref()
                    .and_then(|p| CaptionFormat::from_path(p))
                    .unwrap_or(source_format)
            }
        }
    };
    if !settings_report.as_object().is_some_and(|map| map.is_empty()) {
        report["settings"] = settings_report;
    }
    report["target_format"] = json!(target.name());
    report["cues"] = json!(cues.len());
    if let Some(first) = cues.first() {
        report["first_start_ms"] = json!(first.start_ms);
    }
    if let Some(last) = cues.last() {
        report["last_end_ms"] = json!(last.end_ms);
    }

    if let Some(path) = request.output.as_ref() {
        let document = write_document(&cues, target, &request.style);
        fs::write(path, document.as_bytes())
            .map_err(|error| format!("{}: {error}", path.display()))?;
        report["output"] = json!({ "path": path.display().to_string(), "bytes": document.len() });
    }

    Ok(report)
}

/// The cues of a caption file, read in the format the file holds.
///
/// The window reads the captions of the media it shows with this, so the
/// cues it draws are the cues the program reads.
pub fn cues_of(path: &Path) -> R<(Vec<Cue>, CaptionFormat)> {
    let request = CaptionRequest {
        input: Some(path.to_path_buf()),
        ..CaptionRequest::default()
    };
    let (cues, format, _) = read_cues(&request)?;
    Ok((cues, format))
}

/// The cues the extraction carried, as the report holds them.
pub fn extracted_cues(extracted: &Value, kind: ExtractKind) -> Vec<Cue> {
    let rows = extracted
        .get("cues")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let mut cues = Vec::with_capacity(rows.len());
    for row in rows {
        let start = row.get("start_ms").and_then(Value::as_u64).unwrap_or(0);
        let end = row.get("end_ms").and_then(Value::as_u64).unwrap_or(start);
        let text = match kind {
            ExtractKind::Eia608 => row
                .get("rows")
                .and_then(Value::as_array)
                .map(|rows| {
                    rows.iter()
                        .filter_map(Value::as_str)
                        .collect::<Vec<_>>()
                        .join("\n")
                })
                .unwrap_or_default(),
            ExtractKind::Dtvcc => row
                .get("text")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
        };
        cues.push(Cue::new(start, end, text));
    }
    cues
}

/// The value of a flag, when it is there.
fn option_value(a: &[String], flag: &str) -> R<Option<String>> {
    for (index, value) in a.iter().enumerate() {
        if value == flag {
            return match a.get(index + 1) {
                Some(next) if !next.starts_with("--") => Ok(Some(next.clone())),
                _ => Err(format!("{flag} needs a value")),
            };
        }
    }
    Ok(None)
}

/// The whole number a flag carries.
fn option_integer(a: &[String], flag: &str) -> R<Option<i64>> {
    match option_value(a, flag)? {
        Some(text) => text
            .trim()
            .parse::<i64>()
            .map(Some)
            .map_err(|_| format!("{flag} needs a whole number, not {text:?}")),
        None => Ok(None),
    }
}

/// The value of a flag, when it is there.
///
/// A flag that carries no value of its own is not an error here: the value
/// may come from the settings.
fn optional_value(a: &[String], flag: &str) -> R<Option<String>> {
    for (index, value) in a.iter().enumerate() {
        if value == flag {
            return Ok(a
                .get(index + 1)
                .filter(|next| !next.starts_with("--"))
                .cloned());
        }
    }
    Ok(None)
}

/// Whether a flag is there.
fn flag_present(a: &[String], flag: &str) -> bool {
    a.iter().any(|value| value == flag)
}

/// Build the request the command line describes.
pub fn request_from_cli(a: &[String]) -> R<CaptionRequest> {
    let mut request = CaptionRequest {
        input: a.get(2).map(PathBuf::from),
        output: option_value(a, "--out")?.map(PathBuf::from),
        ..CaptionRequest::default()
    };
    if let Some(text) = option_value(a, "--format")? {
        request.format = Some(CaptionFormat::parse(&text)?);
    }
    request.shift_ms = option_integer(a, "--shift")?;
    if let Some(text) = option_value(a, "--from-rate")? {
        request.from_rate = Some(FrameRate::from_label(&text).ok_or_else(|| unknown_rate(&text))?);
    }
    if flag_present(a, "--conform") {
        // The flag on its own takes the rate the settings hold.
        match optional_value(a, "--conform")? {
            Some(text) => {
                request.to_rate =
                    Some(FrameRate::from_label(&text).ok_or_else(|| unknown_rate(&text))?);
            }
            None => request.conform = true,
        }
    }
    if let Some(text) = option_value(a, "--resolve-overlaps")? {
        request.overlap = Some(OverlapChoice::parse(&text)?);
    }
    if flag_present(a, "--layout") {
        // The flag on its own takes the layout the settings hold.
        match optional_value(a, "--layout")? {
            Some(text) => request.layout = Some(LayoutRequest::parse(&text)?),
            None => request.layout_pass = true,
        }
    }
    if let Some(text) = option_value(a, "--style")? {
        request.style = text;
    }
    if let Some(text) = option_value(a, "--extract-608")? {
        request.media = Some(PathBuf::from(text));
        request.extract = Some(ExtractKind::Eia608);
    }
    if let Some(text) = option_value(a, "--extract-708")? {
        request.media = Some(PathBuf::from(text));
        request.extract = Some(ExtractKind::Dtvcc);
    }
    if let Some(channel) = option_integer(a, "--caption-channel")? {
        request.channel = channel.clamp(0, 3) as u8;
    }
    if let Some(service) = option_integer(a, "--service")? {
        request.service = service.clamp(0, 63) as u8;
    }
    if request.input.is_none() && request.media.is_none() {
        return Err("Give the caption file to work on".to_string());
    }
    Ok(request)
}

/// The command line of the caption surface.
pub fn cli(a: &[String]) -> R<String> {
    let request = request_from_cli(a)?;
    let report = run(&request)?;
    Ok(report.to_string())
}

/// Build the request the served tool describes.
pub fn request_from_rpc(args: &BTreeMap<String, Value>) -> R<CaptionRequest> {
    let mut request = CaptionRequest::default();
    if let Some(input) = args.get("input").and_then(Value::as_str) {
        request.input = Some(PathBuf::from(input));
    }
    if let Some(output) = args.get("output").and_then(Value::as_str) {
        request.output = Some(PathBuf::from(output));
    }
    if let Some(text) = args.get("format").and_then(Value::as_str) {
        request.format = Some(CaptionFormat::parse(text)?);
    }
    if let Some(offset) = args.get("shift_ms").and_then(Value::as_i64) {
        request.shift_ms = Some(offset);
    }
    if let Some(text) = args.get("from_rate").and_then(Value::as_str) {
        request.from_rate = Some(FrameRate::from_label(text).ok_or_else(|| unknown_rate(text))?);
    }
    if let Some(text) = args.get("to_rate").and_then(Value::as_str) {
        request.to_rate = Some(FrameRate::from_label(text).ok_or_else(|| unknown_rate(text))?);
    }
    // The rate the timings are conformed to may come from the settings.
    request.conform = request.to_rate.is_none()
        && args
            .get("conform")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    if let Some(text) = args.get("overlap").and_then(Value::as_str) {
        request.overlap = Some(OverlapChoice::parse(text)?);
    }
    if let Some(text) = args.get("layout").and_then(Value::as_str) {
        request.layout = Some(LayoutRequest::parse(text)?);
    }
    // The layout the cues are measured against may come from the settings.
    request.layout_pass = request.layout.is_none()
        && args
            .get("layout_pass")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    if let Some(text) = args.get("style").and_then(Value::as_str) {
        request.style = text.to_string();
    }
    if let Some(text) = args.get("media").and_then(Value::as_str) {
        request.media = Some(PathBuf::from(text));
    }
    if let Some(text) = args.get("extract").and_then(Value::as_str) {
        request.extract = Some(match text.trim().to_ascii_lowercase().as_str() {
            "eia608" | "608" => ExtractKind::Eia608,
            "dtvcc" | "708" => ExtractKind::Dtvcc,
            other => {
                return Err(format!(
                    "unknown caption kind {other:?}, expected eia608 or dtvcc"
                ))
            }
        });
    }
    if let Some(channel) = args.get("channel").and_then(Value::as_u64) {
        request.channel = channel.clamp(0, 3) as u8;
    }
    if let Some(service) = args.get("service").and_then(Value::as_u64) {
        request.service = service.clamp(0, 63) as u8;
    }
    Ok(request)
}

/// The served tool that converts a caption file.
pub fn rpc(args: &Value) -> R<Value> {
    let request = request_from_rpc(&crate::net::arguments(args))?;
    run(&request)
}

/// The served tool that reads the closed captions out of a media file.
pub fn rpc_extract(args: &Value) -> R<Value> {
    let mut request = request_from_rpc(&crate::net::arguments(args))?;
    if request.media.is_none() {
        return Err("the request names no media file to read".to_string());
    }
    request.extract.get_or_insert(ExtractKind::Eia608);
    request.input = None;
    run(&request)
}

/// One caption payload carried in a media file.
#[derive(Clone, Debug)]
struct CaptionPayload {
    /// The time the payload was carried at, in milliseconds.
    at_ms: u64,
    /// The caption bytes, in the order they were carried.
    bytes: Vec<u8>,
}

/// The caption bytes a media file carries.
fn scan_caption_payloads(data: &[u8]) -> Vec<CaptionPayload> {
    let mut out = Vec::new();
    let mut index = 0usize;
    while index + 6 < data.len() {
        if data[index] != 0 || data[index + 1] != 0 || data[index + 2] != 1 {
            index += 1;
            continue;
        }
        let stream_id = data[index + 3];
        if !(0xE0..=0xEF).contains(&stream_id) {
            index += 1;
            continue;
        }
        let packet_length = ((data[index + 4] as usize) << 8) | data[index + 5] as usize;
        if data[index + 6] >> 6 != 0b10 {
            index += 1;
            continue;
        }
        if index + 9 > data.len() {
            break;
        }
        let has_timestamp = (data[index + 7] >> 6) & 0b11 != 0b01;
        let header_length = data[index + 8] as usize;
        let mut at_ms = 0u64;
        if has_timestamp && index + 14 <= data.len() {
            at_ms = pts_to_ms(&data[index + 9..index + 14]);
        }
        let payload_start = (index + 9 + header_length).min(data.len());
        let payload_end = if packet_length > 0 {
            (index + 6 + packet_length).min(data.len())
        } else {
            data.len()
        };
        if payload_end > payload_start {
            if let Some(bytes) = caption_bytes_of(&data[payload_start..payload_end]) {
                out.push(CaptionPayload { at_ms, bytes });
            }
        }
        index = payload_end.max(index + 1);
    }
    out
}

/// The caption bytes a video packet carries, when it carries any.
fn caption_bytes_of(payload: &[u8]) -> Option<Vec<u8>> {
    let mut found: Vec<u8> = Vec::new();
    let mut index = 0usize;
    while index + 4 <= payload.len() {
        if payload[index] != 0 || payload[index + 1] != 0 || payload[index + 2] != 1 {
            index += 1;
            continue;
        }
        let start_code = payload[index + 3];
        if start_code != 0xB0 {
            index += 1;
            continue;
        }
        let user_data = &payload[index + 4..];
        if user_data.len() < 5 {
            break;
        }
        if &user_data[0..4] != b"GA94" || user_data[4] != 0x03 {
            index += 4;
            continue;
        }
        if let Some(bytes) = cc_data_bytes(&user_data[5..]) {
            found.extend(bytes);
        }
        index += 4;
    }
    if found.is_empty() {
        None
    } else {
        Some(found)
    }
}

/// The caption bytes a caption data block carries.
fn cc_data_bytes(data: &[u8]) -> Option<Vec<u8>> {
    let mut reader = BitReader::new(data);
    let reserved = reader.bit()?;
    if reserved != 1 {
        return None;
    }
    let process_em_data = reader.bit()?;
    let process_cc_data = reader.bit()?;
    let zero_bit = reader.bit()?;
    if zero_bit != 0 {
        return None;
    }
    let marker = reader.bits(5)?;
    if marker != 0x1F {
        return None;
    }
    let count = reader.bits(8)? as usize;
    if process_em_data == 1 {
        reader.bits(8)?;
    }
    if process_cc_data != 1 {
        return None;
    }
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let valid = reader.bit()?;
        let kind = reader.bits(2)?;
        let data_byte = reader.bits(8)? as u8;
        if valid == 1 {
            // The kind says which captions the byte carries: the first and
            // second analog field, or the two halves of a digital packet.
            out.push(((kind << 8) as u8) | data_byte);
        }
    }
    Some(out)
}

/// A most-significant-bit-first reader over a byte slice.
struct BitReader<'a> {
    bytes: &'a [u8],
    position: usize,
}

impl<'a> BitReader<'a> {
    /// Build a reader over the bytes.
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, position: 0 }
    }

    /// Read one bit.
    fn bit(&mut self) -> Option<u8> {
        let byte = *self.bytes.get(self.position / 8)?;
        let shift = 7 - (self.position % 8);
        self.position += 1;
        Some((byte >> shift) & 1)
    }

    /// Read a count of bits as a number.
    fn bits(&mut self, count: usize) -> Option<u32> {
        let mut value = 0u32;
        for _ in 0..count {
            value = (value << 1) | u32::from(self.bit()?);
        }
        Some(value)
    }
}

/// The time a presentation timestamp carries, in milliseconds.
fn pts_to_ms(pts: &[u8]) -> u64 {
    if pts.len() < 5 {
        return 0;
    }
    let value = (u64::from((pts[0] >> 1) & 0x07) << 30)
        | (u64::from(pts[1]) << 22)
        | (u64::from((pts[2] >> 1) & 0x7F) << 15)
        | (u64::from(pts[3]) << 7)
        | u64::from((pts[4] >> 1) & 0x7F);
    value * 1_000 / 90_000
}

/// The caption bytes carried in a program stream, read into cues.
pub fn extract_from_media(
    media: &Path,
    kind: ExtractKind,
    channel: u8,
    service: u8,
) -> R<Value> {
    let data =
        fs::read(media).map_err(|error| format!("{}: {error}", media.display()))?;
    let payloads = scan_caption_payloads(&data);
    let mut report = json!({
        "media": media.display().to_string(),
        "kind": kind.name(),
        "payloads": payloads.len(),
    });
    match kind {
        ExtractKind::Eia608 => {
            let mut packets: Vec<(Vec<u8>, u64)> = Vec::new();
            for payload in &payloads {
                let field: Vec<u8> = payload
                    .bytes
                    .iter()
                    .filter_map(|byte| match byte >> 8 {
                        0 => Some(byte & 0xFF),
                        _ => None,
                    })
                    .collect();
                if !field.is_empty() {
                    packets.push((field, payload.at_ms));
                }
            }
            let cues = decode_cea608(&packets, channel);
            report["cues"] = json!(cues
                .iter()
                .map(|cue| json!({
                    "start_ms": cue.start_ms,
                    "end_ms": cue.end_ms,
                    "channel": cue.channel,
                    "rows": cue.rows,
                }))
                .collect::<Vec<_>>());
            report["count"] = json!(cues.len());
        }
        ExtractKind::Dtvcc => {
            let mut packets: Vec<(Vec<u8>, u64, u8)> = Vec::new();
            let mut pending: Vec<u8> = Vec::new();
            for payload in &payloads {
                for byte in &payload.bytes {
                    let kind_bits = byte >> 8;
                    let data_byte = byte & 0xFF;
                    if kind_bits == 2 {
                        pending.clear();
                        pending.push(data_byte);
                    } else if kind_bits == 3 {
                        pending.push(data_byte);
                        if pending.len() >= 2 {
                            let size = pending[1] as usize;
                            if pending.len() >= 2 + size {
                                let block = pending[2..2 + size].to_vec();
                                packets.push((block, payload.at_ms, service));
                                pending.clear();
                            }
                        }
                    }
                }
            }
            let cues = decode_cea708(&packets);
            report["cues"] = json!(cues
                .iter()
                .map(|cue| json!({
                    "start_ms": cue.start_ms,
                    "end_ms": cue.end_ms,
                    "service": cue.service,
                    "text": cue.text,
                    "color": cue.color,
                }))
                .collect::<Vec<_>>());
            report["count"] = json!(cues.len());
        }
    }
    Ok(report)
}

/// The fault a reader reports when it meets a frame rate it does not know.
fn unknown_rate(text: &str) -> String {
    let known = standard_rates()
        .iter()
        .map(|rate| rate.label().to_string())
        .collect::<Vec<_>>()
        .join(", ");
    format!("unknown frame rate {text:?}, the known rates are {known}")
}

/// The frame rates the window offers, in the order they are shown.
pub fn standard_rates() -> Vec<FrameRate> {
    vec![
        FrameRate::RATE_23976,
        FrameRate::RATE_24,
        FrameRate::RATE_25,
        FrameRate::RATE_2997,
        FrameRate::RATE_30,
    ]
}

/// The usage of the caption surface, as the help shows it.
pub const USAGE: &str = "--captions <file> [--out <file>] [--format srt|vtt|ass] [--shift <ms>] \
     [--from-rate <label>] [--conform [<label>]] [--resolve-overlaps trim|merge|drop] \
     [--layout [<width>x<height>:<margin_x>:<margin_y>:<font_size>[:<ratio>[:<spacing>[:<budget>]]]]] \
     [--style <name>] [--extract-608 <media>] [--extract-708 <media>] [--caption-channel <n>] \
     [--service <n>]. \
     A conform without a label takes the rate the settings hold and a layout without a frame \
     takes the layout the settings hold: the command line first, then the environment, then \
     the settings file, then the window.";
