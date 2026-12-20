//! The colour grading of a picture: the settings that describe it, the
//! engine that applies it and the table it can be written as.
//!
//! The module joins the pieces the colour engine holds: the primary
//! correction of the picture, the three-way wheels, the tone curves, the
//! secondary keys and the cube table. It also joins the high dynamic range
//! work: a picture that carries a light above the range of the target is
//! brought down by a tone mapping operator before the grade is applied to
//! it.
//!
//! The order of the work is fixed:
//!
//! 1. the picture is brought down into the range of the target, when the
//!    source carries a light above it;
//! 2. the primary correction shapes the whole picture;
//! 3. the three-way wheels shape the shadows, the midtones and the
//!    highlights;
//! 4. the tone curves shape the tone of the picture and of each channel;
//! 5. the secondary keys correct the colours inside the ranges they hold;
//! 6. the cube table maps the result through the colour space it was made
//!    for.
//!
//! A grade with nothing in it leaves the picture exactly as it was.

use std::path::Path;

use serde_json::{json, Map, Value};

use crate::color_scopes::{
    CurvePoint, CubeLut, Frame, Grade as Wheels, HslRange, Key, KeyCorrection, Keyer,
    LutInterpolation, PrimaryCorrection, ToneCurve, ToneMaps, Wheel,
};
use crate::hdr_color::{ColourSpace, PictureSettings, ToneMapper, TransferFunction};

/// The result of an operation that can fail.
pub type R<T> = Result<T, String>;

/// The default peak light of a high dynamic range source, in candelas per
/// square metre.
///
/// The peak is the light the picture was mastered at, and a picture that
/// carries no light level of its own is taken to have been mastered at the
/// peak the standard names for the curve it carries.
pub const DEFAULT_SOURCE_PEAK: f64 = 1000.0;

/// The default peak light of the target, in candelas per square metre.
///
/// The target is the display the picture is shown on, and a display of the
/// high definition range reaches the peak of the white it shows.
pub const DEFAULT_TARGET_PEAK: f64 = 100.0;

/// The default size of the edge of an exported cube table.
///
/// The table is sampled on a grid of this many points along each edge, and
/// the grid is the whole of the resolution of the table.
pub const DEFAULT_CUBE_SIZE: usize = 33;

/// The tone mapping of a high dynamic range picture.
///
/// The tone map is what brings a picture that carries a light above the
/// range of the target down into that range. It is off until it is asked
/// for, and the peaks it works between are the peaks the caller names.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HdrToneMap {
    /// Whether the tone mapping runs at all.
    pub enabled: bool,
    /// Whether the source decides whether the tone mapping runs.
    ///
    /// A tone map that is left to the source runs when the source carries a
    /// light above the range of the target and stays off when it does not.
    /// A tone map that is asked for runs either way.
    pub auto: bool,
    /// The operator that sends the picture into the range of the target.
    pub operator: ToneMapper,
    /// The peak light of the source, in candelas per square metre.
    pub source_peak_nits: f64,
    /// The peak light of the target, in candelas per square metre.
    pub target_peak_nits: f64,
    /// The curve of the source, when the caller names one.
    ///
    /// A source that names no curve is read from the stream itself.
    pub source_transfer: Option<TransferFunction>,
    /// The colour space of the source, when the caller names one.
    ///
    /// A source that names no colour space is read from the stream itself.
    pub source_primaries: Option<ColourSpace>,
}

impl Default for HdrToneMap {
    /// The tone mapping that is off.
    fn default() -> Self {
        HdrToneMap {
            enabled: false,
            auto: true,
            operator: ToneMapper::AcesFilmic,
            source_peak_nits: DEFAULT_SOURCE_PEAK,
            target_peak_nits: DEFAULT_TARGET_PEAK,
            source_transfer: None,
            source_primaries: None,
        }
    }
}

impl HdrToneMap {
    /// The settings of the source and of the target.
    ///
    /// The source carries the curve and the colour space that were named,
    /// and the target is the high definition range with the peak the caller
    /// asked for.
    pub fn settings(&self) -> (PictureSettings, PictureSettings) {
        let transfer = self
            .source_transfer
            .unwrap_or(TransferFunction::PerceptualQuantiser);
        let space = self.source_primaries.unwrap_or(ColourSpace::WideGamut);
        let source = PictureSettings {
            space,
            transfer,
            content_peak: self.source_peak_nits,
            display_peak: self.source_peak_nits,
            white: if transfer.is_hdr() { 203.0 } else { 100.0 },
        };
        let target = PictureSettings {
            space: ColourSpace::HighDefinition,
            transfer: TransferFunction::HighDefinition,
            content_peak: self.target_peak_nits,
            display_peak: self.target_peak_nits,
            white: 100.0,
        };
        (source, target)
    }

    /// Brings a picture into the range of the target.
    pub fn apply(&self, frame: &Frame, _workers: usize) -> R<Frame> {
        if !self.enabled {
            return Ok(frame.clone());
        }
        if !self.source_peak_nits.is_finite() || self.source_peak_nits <= 0.0 {
            return Err("The peak light of the source is not a number".to_string());
        }
        if !self.target_peak_nits.is_finite() || self.target_peak_nits <= 0.0 {
            return Err("The peak light of the target is not a number".to_string());
        }
        let (source, target) = self.settings();
        let samples = frame_to_f32(frame);
        let mapped = crate::hdr_color::tone_map_to_sdr(&samples, source, target, self.operator)?;
        Ok(frame_from_f32(&mapped, frame.width, frame.height))
    }

    /// Reads the tone mapping out of a description of it.
    pub fn from_json(value: &Value) -> R<HdrToneMap> {
        HdrToneMap::from_json_over(value, &HdrToneMap::default())
    }

    /// Reads the tone mapping out of a description of it, over one already
    /// held.
    ///
    /// A description that names the switch of the tone map asks for it or
    /// refuses it outright, so the source no longer decides. A description
    /// that leaves the switch alone keeps the way the tone map was held.
    pub fn from_json_over(value: &Value, base: &HdrToneMap) -> R<HdrToneMap> {
        let mut tone = *base;
        if let Some(enabled) = value.get("enabled") {
            tone.auto = false;
            tone.enabled = enabled
                .as_bool()
                .ok_or("The tone map carries an enabled field that is not true or false")?;
        }
        if let Some(auto) = value.get("auto") {
            tone.auto = auto
                .as_bool()
                .ok_or("The tone map carries an auto field that is not true or false")?;
        }
        if let Some(operator) = value.get("operator").and_then(Value::as_str) {
            tone.operator = ToneMapper::from_label(operator)
                .ok_or_else(|| format!("There is no tone mapping operator called {operator}"))?;
        }
        if value.get("source_peak_nits").is_some() {
            tone.source_peak_nits = number(value, "source_peak_nits")?
                .ok_or("The peak light of the source is not a number")?;
        }
        if value.get("target_peak_nits").is_some() {
            tone.target_peak_nits = number(value, "target_peak_nits")?
                .ok_or("The peak light of the target is not a number")?;
        }
        if let Some(transfer) = value.get("source_transfer").and_then(Value::as_str) {
            tone.source_transfer = Some(
                TransferFunction::from_label(transfer)
                    .ok_or_else(|| format!("There is no curve called {transfer}"))?,
            );
        }
        if let Some(primaries) = value.get("source_primaries").and_then(Value::as_str) {
            tone.source_primaries = Some(
                match primaries {
                    "bt709" | "high_definition" => ColourSpace::HighDefinition,
                    "bt601" | "standard_definition" => ColourSpace::StandardDefinition,
                    "bt2020" | "wide" | "wide_gamut" => ColourSpace::WideGamut,
                    other => {
                        return Err(format!("There is no colour space called {other}"));
                    }
                },
            );
        }
        Ok(tone)
    }

    /// The description of the tone mapping.
    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "auto": self.auto,
            "operator": self.operator.label(),
            "source_peak_nits": self.source_peak_nits,
            "target_peak_nits": self.target_peak_nits,
            "source_transfer": self.source_transfer.map(|t| match t {
                TransferFunction::StandardDefinition => "bt601",
                TransferFunction::HighDefinition => "bt709",
                TransferFunction::PerceptualQuantiser => "pq",
                TransferFunction::HybridLogarithmic => "hlg",
            }),
            "source_primaries": self.source_primaries.map(|space| match space {
                ColourSpace::StandardDefinition => "bt601",
                ColourSpace::HighDefinition => "bt709",
                ColourSpace::WideGamut => "bt2020",
            }),
        })
    }
}

/// The whole grade of a picture.
///
/// The grade holds the primary correction, the three-way wheels, the tone
/// curves, the secondary keys, the cube table and the tone mapping of a
/// high dynamic range picture.
#[derive(Clone, Debug)]
pub struct Grade {
    /// Whether the grade runs at all.
    ///
    /// A grade that is turned off leaves the picture exactly as it was,
    /// whatever it holds.
    pub enabled: bool,
    /// The primary correction of the picture.
    pub primary: PrimaryCorrection,
    /// The three-way wheels of the picture.
    pub wheels: Wheels,
    /// The tone curves of the picture.
    pub curves: ToneMaps,
    /// The secondary keys of the picture.
    pub keys: Keyer,
    /// The cube table the picture is mapped through, when there is one.
    pub lut: Option<CubeLut>,
    /// The path the cube table was read from.
    ///
    /// The path is kept so that a grade can be told about the table it
    /// holds and can be written out again with the table named in it.
    pub lut_path: Option<String>,
    /// The strength of the cube table.
    pub lut_intensity: f64,
    /// The way the cube table is read.
    pub lut_interpolation: LutInterpolation,
    /// The tone mapping of the picture, when it carries one.
    pub hdr: Option<HdrToneMap>,
}

impl Default for Grade {
    /// The grade that leaves the picture alone.
    fn default() -> Grade {
        Grade {
            enabled: true,
            primary: PrimaryCorrection::default(),
            wheels: Wheels::default(),
            curves: ToneMaps::neutral(),
            keys: Keyer::default(),
            lut: None,
            lut_path: None,
            lut_intensity: 1.0,
            lut_interpolation: LutInterpolation::Tetrahedral,
            hdr: None,
        }
    }
}

impl Grade {
    /// The grade that leaves the picture alone.
    pub fn neutral() -> Grade {
        Grade::default()
    }

    /// Whether the grade leaves the picture alone.
    pub fn is_neutral(&self) -> bool {
        if !self.enabled {
            return true;
        }
        self.primary.is_neutral()
            && self.wheels == Wheels::default()
            && self.curves == ToneMaps::neutral()
            && self.keys.keys.is_empty()
            && self.lut.is_none()
            && self.lut_intensity == 1.0
            && self.lut_interpolation == LutInterpolation::Tetrahedral
            && match &self.hdr {
                None => true,
                Some(hdr) => !hdr.enabled,
            }
    }

    /// Runs the whole grade over a picture.
    ///
    /// The picture is brought down into the range of the target first when
    /// the source carries a light above it, and the grade is applied to the
    /// picture that comes out of that.
    pub fn apply(&self, frame: &Frame, workers: usize) -> R<Frame> {
        if !self.enabled {
            return Ok(frame.clone());
        }
        let current = match &self.hdr {
            Some(hdr) => hdr.apply(frame, workers)?,
            None => frame.clone(),
        };
        self.apply_grade(&current, workers)
    }

    /// Runs the grade of the picture over it, without the tone mapping.
    ///
    /// This is the part of the grade that a cube table can hold, so it is
    /// the part that is written out as one.
    pub fn apply_grade(&self, frame: &Frame, workers: usize) -> R<Frame> {
        let current = self.primary.apply(frame, workers)?;
        let current = self.wheels.apply(&current, workers)?;
        let current = self.curves.apply(&current, workers)?;
        let current = self.keys.apply(&current, workers)?;
        match &self.lut {
            Some(table) => table.apply_with(
                &current,
                workers,
                self.lut_intensity,
                self.lut_interpolation,
            ),
            None => Ok(current),
        }
    }

    /// Reads a grade out of a description of it.
    ///
    /// The description is a set of named fields: the primary correction at
    /// the top level, the wheels beside it, and the curves, the keys, the
    /// table and the tone mapping under their own names. A field that is
    /// not named keeps the value the grade holds already.
    ///
    /// Every control also has a name of its own, so that a setting may
    /// hold one control on its own: `lift_red` holds the red of the lift,
    /// `curve_luma` holds the curve of the luma, `lut_intensity` holds the
    /// strength of the table and `hdr_operator` holds the operator of the
    /// tone mapping. A description that names both the control on its own
    /// and the group it belongs to is taken by the group, because the group
    /// is the fuller description of the two.
    pub fn from_json(value: &Value) -> R<Grade> {
        let mut grade = Grade::neutral();
        grade.primary = PrimaryCorrection {
            exposure: number(value, "exposure")?.unwrap_or(grade.primary.exposure),
            contrast: number(value, "contrast")?.unwrap_or(grade.primary.contrast),
            highlights: number(value, "highlights")?.unwrap_or(grade.primary.highlights),
            shadows: number(value, "shadows")?.unwrap_or(grade.primary.shadows),
            whites: number(value, "whites")?.unwrap_or(grade.primary.whites),
            blacks: number(value, "blacks")?.unwrap_or(grade.primary.blacks),
            temperature: number(value, "temperature")?.unwrap_or(grade.primary.temperature),
            tint: number(value, "tint")?.unwrap_or(grade.primary.tint),
            saturation: number(value, "saturation")?.unwrap_or(grade.primary.saturation),
            vibrance: number(value, "vibrance")?.unwrap_or(grade.primary.vibrance),
        };
        grade.primary.checked()?;
        if let Some(enabled) = value.get("enabled") {
            grade.enabled = enabled
                .as_bool()
                .ok_or("The grade carries an enabled field that is not true or false")?;
        }
        let lift = wheel_fields(value, "lift", grade.wheels.lift)?;
        let gamma = wheel_fields(value, "gamma", grade.wheels.gamma)?;
        let gain = wheel_fields(value, "gain", grade.wheels.gain)?;
        grade.wheels = Wheels {
            lift: wheel(value.get("lift"), lift)?,
            gamma: wheel(value.get("gamma"), gamma)?,
            gain: wheel(value.get("gain"), gain)?,
            pivot: number(value, "pivot")?.unwrap_or(grade.wheels.pivot),
        };
        let luma = parsed_field(value, "curve_luma")?;
        let red = parsed_field(value, "curve_red")?;
        let green = parsed_field(value, "curve_green")?;
        let blue = parsed_field(value, "curve_blue")?;
        let default = ToneMaps::neutral();
        let mut curves = ToneMaps {
            luma: curve(luma.as_ref(), &default.luma)?,
            red: curve(red.as_ref(), &default.red)?,
            green: curve(green.as_ref(), &default.green)?,
            blue: curve(blue.as_ref(), &default.blue)?,
        };
        if let Some(described) = value.get("curves") {
            curves = ToneMaps {
                luma: curve(described.get("luma"), &curves.luma)?,
                red: curve(described.get("red"), &curves.red)?,
                green: curve(described.get("green"), &curves.green)?,
                blue: curve(described.get("blue"), &curves.blue)?,
            };
        }
        grade.curves = curves;
        if let Some(list) = keys_field(value, "hsl_keys")? {
            let mut built = Vec::with_capacity(list.len());
            for entry in list {
                built.push(key(&entry)?);
            }
            grade.keys = Keyer::new(built);
        }
        if let Some(keys) = value.get("hsl") {
            let list = keys
                .as_array()
                .ok_or("The secondary keys are a list of keys")?;
            let mut built = Vec::with_capacity(list.len());
            for entry in list {
                built.push(key(entry)?);
            }
            grade.keys = Keyer::new(built);
        }
        if let Some(path) = value.get("lut_path").and_then(Value::as_str) {
            if path.is_empty() {
                grade.lut = None;
                grade.lut_path = None;
            } else {
                grade.lut = Some(CubeLut::read(Path::new(path))?);
                grade.lut_path = Some(path.to_owned());
            }
        }
        if let Some(intensity) = number(value, "lut_intensity")? {
            if !(0.0..=1.0).contains(&intensity) {
                return Err("The strength of the table is between zero and one".to_string());
            }
            grade.lut_intensity = intensity;
        }
        if let Some(name) = value.get("lut_interpolation").and_then(Value::as_str) {
            grade.lut_interpolation = LutInterpolation::from_name(name)
                .ok_or_else(|| format!("There is no way of reading a table called {name}"))?;
        }
        if let Some(entry) = value.get("lut") {
            if entry.is_null() {
                grade.lut = None;
                grade.lut_path = None;
            } else {
                let intensity = number(entry, "intensity")?.unwrap_or(grade.lut_intensity);
                if !(0.0..=1.0).contains(&intensity) {
                    return Err("The strength of the table is between zero and one".to_string());
                }
                grade.lut_intensity = intensity;
                if let Some(name) = entry.get("interpolation").and_then(Value::as_str) {
                    grade.lut_interpolation = LutInterpolation::from_name(name)
                        .ok_or_else(|| format!("There is no way of reading a table called {name}"))?;
                }
                match entry.get("path").and_then(Value::as_str) {
                    None => {
                        grade.lut = None;
                        grade.lut_path = None;
                    }
                    Some(path) => {
                        grade.lut = Some(CubeLut::read(Path::new(path))?);
                        grade.lut_path = Some(path.to_owned());
                    }
                }
            }
        }
        let flat = hdr_fields(value)?;
        if let Some(entry) = value.get("hdr") {
            if entry.is_null() {
                grade.hdr = None;
            } else {
                let base = flat.unwrap_or_default();
                grade.hdr = Some(HdrToneMap::from_json_over(entry, &base)?);
            }
        } else if let Some(tone) = flat {
            grade.hdr = Some(tone);
        }
        Ok(grade)
    }

    /// The description of the grade.
    pub fn to_json(&self) -> Value {
        json!({
            "enabled": self.enabled,
            "exposure": self.primary.exposure,
            "contrast": self.primary.contrast,
            "highlights": self.primary.highlights,
            "shadows": self.primary.shadows,
            "whites": self.primary.whites,
            "blacks": self.primary.blacks,
            "temperature": self.primary.temperature,
            "tint": self.primary.tint,
            "saturation": self.primary.saturation,
            "vibrance": self.primary.vibrance,
            "pivot": self.wheels.pivot,
            "lift_red": self.wheels.lift.red,
            "lift_green": self.wheels.lift.green,
            "lift_blue": self.wheels.lift.blue,
            "gamma_red": self.wheels.gamma.red,
            "gamma_green": self.wheels.gamma.green,
            "gamma_blue": self.wheels.gamma.blue,
            "gain_red": self.wheels.gain.red,
            "gain_green": self.wheels.gain.green,
            "gain_blue": self.wheels.gain.blue,
            "curve_luma": curve_json(&self.curves.luma),
            "curve_red": curve_json(&self.curves.red),
            "curve_green": curve_json(&self.curves.green),
            "curve_blue": curve_json(&self.curves.blue),
            "hsl_keys": self.keys.keys.iter().map(key_json).collect::<Vec<Value>>(),
            "lut_path": self.lut_path.clone().map(Value::from).unwrap_or(Value::Null),
            "lut_intensity": self.lut_intensity,
            "lut_interpolation": self.lut_interpolation.label(),
            "hdr_enabled": match &self.hdr {
                None => Value::Null,
                Some(hdr) => Value::from(match (hdr.auto, hdr.enabled) {
                    (true, _) => "auto",
                    (false, true) => "on",
                    (false, false) => "off",
                }),
            },
            "hdr_operator": match &self.hdr {
                None => Value::Null,
                Some(hdr) => Value::from(hdr.operator.label()),
            },
            "hdr_source_peak_nits": match &self.hdr {
                None => Value::Null,
                Some(hdr) => Value::from(hdr.source_peak_nits),
            },
            "hdr_target_peak_nits": match &self.hdr {
                None => Value::Null,
                Some(hdr) => Value::from(hdr.target_peak_nits),
            },
        })
    }
}

/// The commands the colour grading answers to on the command line.
///
/// The grading is applied to a picture that is written out as a graded
/// picture, and the grade is written out as a cube table.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GradingCommand {
    /// Grade a picture and write the graded picture.
    Apply,
    /// Write the grade out as a cube table.
    ExportLut,
}

/// The command a flag names, when it names one of the grading commands.
pub fn grading_command(flag: &str) -> Option<GradingCommand> {
    match flag {
        "--color-grade" => Some(GradingCommand::Apply),
        "--color-grade-export-lut" => Some(GradingCommand::ExportLut),
        _ => None,
    }
}

/// Runs one of the grading commands.
///
/// The command takes the source and the output of the picture, and the
/// grade itself either as a document of named fields or as named flags.
pub fn run_command(command: GradingCommand, args: &[String]) -> R<String> {
    let mut request = cli_request(command, args)?;
    match command {
        GradingCommand::Apply => {
            if !request.contains_key("source") || !request.contains_key("output") {
                return Err("The grading command needs a source and an output".to_string());
            }
            request.insert("action".into(), json!("apply"));
        }
        GradingCommand::ExportLut => {
            if !request.contains_key("output") {
                return Err("The table command needs an output".to_string());
            }
            request.insert("action".into(), json!("export_lut"));
        }
    }
    let answer = crate::engine_cli::operation("color_grade", &Value::Object(request).to_string())?;
    Ok(answer.to_string())
}

/// The request a command line names.
///
/// A document of named fields may stand for the whole request, and the
/// flags name the fields one at a time. The source and the output come
/// first, and the table command takes only the output.
fn cli_request(command: GradingCommand, args: &[String]) -> R<Map<String, Value>> {
    if let Some(first) = args.first() {
        if first.trim_start().starts_with('{') {
            let parsed: Value =
                serde_json::from_str(first).map_err(|error| format!("The grade document is not valid: {error}"))?;
            return parsed
                .as_object()
                .cloned()
                .ok_or_else(|| "The grade document is not a set of named fields".to_string());
        }
    }
    let mut request = Map::new();
    let mut positional = Vec::new();
    let mut index = 0;
    while index < args.len() {
        let argument = &args[index];
        let Some(name) = argument.strip_prefix("--") else {
            positional.push(argument.clone());
            index += 1;
            continue;
        };
        match name {
            "grade" => {
                request.insert("enabled".into(), json!(true));
                index += 1;
                continue;
            }
            "no-grade" => {
                request.insert("enabled".into(), json!(false));
                index += 1;
                continue;
            }
            _ => {}
        }
        let Some(value) = args.get(index + 1) else {
            return Err(format!("The {name} of the grade needs a value"));
        };
        let field = match name {
            "bitrate" => "bitrate_kbps".to_owned(),
            "hdr" => "hdr_enabled".to_owned(),
            _ => name.replace('-', "_"),
        };
        request.insert(field.clone(), field_value(&field, value)?);
        index += 2;
    }
    let mut names = positional.into_iter();
    match command {
        GradingCommand::Apply => {
            if let Some(source) = names.next() {
                request.insert("source".into(), json!(source));
            }
            if let Some(output) = names.next() {
                request.insert("output".into(), json!(output));
            }
        }
        GradingCommand::ExportLut => {
            if let Some(output) = names.next() {
                request.insert("output".into(), json!(output));
            }
        }
    }
    Ok(request)
}

/// The value a flag of the grade holds.
fn field_value(field: &str, text: &str) -> R<Value> {
    match field {
        "enabled" => Ok(json!(text == "true" || text == "on")),
        "curve_luma" | "curve_red" | "curve_green" | "curve_blue" | "hsl_keys" => {
            let parsed: Value = serde_json::from_str(text)
                .map_err(|error| format!("The {field} of the grade is not a list: {error}"))?;
            Ok(parsed)
        }
        "lut_path" | "lut_interpolation" | "hdr_enabled" | "hdr_operator" | "settings" => {
            Ok(json!(text))
        }
        "size" | "height" | "bitrate_kbps" => {
            let value: u64 = text
                .parse()
                .map_err(|_| format!("The {field} of the grade is not a whole number"))?;
            Ok(json!(value))
        }
        _ => {
            let value: f64 = text
                .parse()
                .map_err(|_| format!("The {field} of the grade is not a number"))?;
            Ok(json!(value))
        }
    }
}

/// The tone mapping of a high dynamic range picture, on its own.
///
/// The picture is brought down into the range of the target and written out
/// as a picture of the high definition range, and nothing else of the grade
/// is applied to it.
pub fn tone_map(input: &Value) -> R<Value> {
    let mut grade = Grade::neutral();
    grade.hdr = tone_of(input)?;
    let mut answer = write_graded(input, grade)?;
    if let Some(object) = answer.as_object_mut() {
        object.insert("action".into(), json!("tone_map"));
    }
    Ok(answer)
}

/// The tone mapping a request names.
fn tone_of(input: &Value) -> R<Option<HdrToneMap>> {
    let mut document = Map::new();
    for field in [
        "hdr_enabled",
        "hdr_operator",
        "hdr_source_peak_nits",
        "hdr_target_peak_nits",
        "hdr_source_transfer",
        "hdr_source_primaries",
    ] {
        if let Some(entry) = input.get(field) {
            document.insert(field.to_owned(), entry.clone());
        }
    }
    let flat = hdr_fields(&Value::Object(document))?;
    match input.get("hdr") {
        None => Ok(flat),
        Some(entry) if entry.is_null() => Ok(None),
        Some(entry) => {
            let base = flat.unwrap_or_default();
            Ok(Some(HdrToneMap::from_json_over(entry, &base)?))
        }
    }
}

/// The grade the settings hold.
///
/// The grade is read out of the settings that hold it, and the environment
/// is read over the saved value, so the grade of a render is the grade the
/// program was last told to use.
pub fn grade_from_settings(settings: &crate::settings_registry::SettingsRegistry) -> R<Grade> {
    let mut document = Map::new();
    for &(key, field, _label, _kind, _unit, _default, _rule) in
        crate::settings_registry::GRADE_SETTINGS
    {
        let Some(descriptor) = settings.descriptor(key) else {
            continue;
        };
        let (saved, _origin) = settings.get_with_origin(key).map_err(|e| e.to_string())?;
        let value = match crate::overrides::studio_environment(key)? {
            Some((variable, raw)) => {
                let value = crate::settings_registry::parse_text_value(descriptor.kind, &raw)
                    .map_err(|e| format!("{variable}: {e}"))?;
                descriptor
                    .rule
                    .check(descriptor.kind, &value)
                    .map_err(|e| format!("{variable}: {e}"))?;
                value.to_json()
            }
            None => saved.to_json(),
        };
        document.insert(field.to_owned(), value);
    }
    Grade::from_json(&Value::Object(document))
}

/// The grade of a picture, read out of an eight bit colour picture.
pub fn grade_rgb24(grade: &Grade, rgb: &[u8], width: usize, height: usize) -> R<Vec<u8>> {
    if width == 0 || height == 0 {
        return Err("The picture has no size".to_string());
    }
    if rgb.len() < width * height * 3 {
        return Err("The picture does not hold whole colour values".to_string());
    }
    let count = width * height;
    let mut red = Vec::with_capacity(count);
    let mut green = Vec::with_capacity(count);
    let mut blue = Vec::with_capacity(count);
    for index in 0..count {
        red.push(rgb[index * 3]);
        green.push(rgb[index * 3 + 1]);
        blue.push(rgb[index * 3 + 2]);
    }
    let frame = Frame::from_eight_bit(width, height, &red, &green, &blue)?;
    let graded = grade.apply(&frame, 0)?;
    let (red, green, blue) = graded.to_eight_bit();
    let mut out = Vec::with_capacity(count * 3);
    for index in 0..count {
        out.push(red[index]);
        out.push(green[index]);
        out.push(blue[index]);
    }
    Ok(out)
}

/// The grade of a picture, written out as a cube table.
///
/// The whole of the grade is sampled on a grid of `size` points along each
/// edge of the colour space, and the grid is written as the table. The
/// table therefore holds everything the grade does to a colour, and a
/// picture that is mapped through it comes out the same as the picture the
/// grade would have made.
pub fn export_cube(grade: &Grade, size: usize) -> R<String> {
    if size < 2 {
        return Err("A cube table needs at least two samples along an edge".to_string());
    }
    let mut grid = Frame::new(size, size * size)?;
    for blue in 0..size {
        for green in 0..size {
            for red in 0..size {
                let index = (blue * size + green) * size + red;
                let last = (size - 1) as f64;
                grid.red[index] = to_sample(red as f64 / last);
                grid.green[index] = to_sample(green as f64 / last);
                grid.blue[index] = to_sample(blue as f64 / last);
            }
        }
    }
    let graded = grade.apply_grade(&grid, 0)?;
    let mut text = String::new();
    text.push_str("TITLE \"Graded picture\"\n");
    text.push_str(&format!("LUT_3D_SIZE {size}\n"));
    text.push_str("DOMAIN_MIN 0.0 0.0 0.0\n");
    text.push_str("DOMAIN_MAX 1.0 1.0 1.0\n");
    for index in 0..size * size * size {
        let red = graded.red[index] as f64 / 65535.0;
        let green = graded.green[index] as f64 / 65535.0;
        let blue = graded.blue[index] as f64 / 65535.0;
        text.push_str(&format!("{red:.6} {green:.6} {blue:.6}\n"));
    }
    Ok(text)
}

/// The grade of a picture, written out as a cube table in a file.
pub fn export_cube_file(grade: &Grade, path: &Path, size: usize) -> R<()> {
    let text = export_cube(grade, size)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    std::fs::write(path, text).map_err(|e| format!("{}: {e}", path.display()))
}

/// The size of the table a request names.
///
/// The size is a whole number of samples along each side of the table, and
/// it is read from the request as a number or as the text of a number.
fn table_size(value: &Value) -> R<f64> {
    let size = match value {
        Value::Number(number) => number
            .as_f64()
            .ok_or_else(|| "The size of the table is not a number".to_string())?,
        Value::String(text) => text
            .parse::<f64>()
            .map_err(|_| "The size of the table is not a number".to_string())?,
        _ => return Err("The size of the table is not a number".to_string()),
    };
    if size < 2.0 || size.fract() != 0.0 {
        return Err("The size of the table is a whole number of samples".to_string());
    }
    Ok(size)
}

/// The high dynamic range signalling found in a source.
///
/// The signalling is what the stream itself says about the picture: the
/// curve it carries and the colour space it is made in.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DetectedHdr {
    /// The curve the picture carries.
    pub transfer: TransferFunction,
    /// The colour space the picture is made in.
    pub primaries: ColourSpace,
    /// Whether the picture carries a light above the standard range.
    pub is_hdr: bool,
}

/// The high dynamic range signalling of a source file.
pub fn detect_hdr(source: &Path) -> R<Option<DetectedHdr>> {
    let tracks = crate::media_pipeline::mp4::read_tracks(source)?;
    let video = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The source has no video track")?;
    let Some(colour) = video.colour else {
        return Ok(None);
    };
    let transfer = match colour.transfer {
        16 => Some(TransferFunction::PerceptualQuantiser),
        18 => Some(TransferFunction::HybridLogarithmic),
        1 => Some(TransferFunction::HighDefinition),
        6 => Some(TransferFunction::StandardDefinition),
        _ => None,
    };
    let primaries = match colour.primaries {
        9 => Some(ColourSpace::WideGamut),
        1 => Some(ColourSpace::HighDefinition),
        6 => Some(ColourSpace::StandardDefinition),
        _ => None,
    };
    let transfer = match transfer {
        Some(transfer) => transfer,
        None => return Ok(None),
    };
    let primaries = primaries.unwrap_or(ColourSpace::HighDefinition);
    Ok(Some(DetectedHdr {
        transfer,
        primaries,
        is_hdr: transfer.is_hdr(),
    }))
}

/// The description of the grade, for the caller that asks what it can set.
pub fn describe(input: &Value) -> R<Value> {
    let grade = Grade::from_json(&document(input)?)?;
    Ok(json!({
        "action": "describe",
        "grade": grade.to_json(),
        "neutral": grade.is_neutral(),
        "operators": ["reinhard", "aces", "hable", "bt2390", "mobius"],
        "interpolations": ["tetrahedral", "trilinear"],
        "curves": ["luma", "red", "green", "blue"],
        "parameters": [
            "enabled", "exposure", "contrast", "highlights", "shadows", "whites", "blacks",
            "temperature", "tint", "saturation", "vibrance", "pivot", "lift_red", "lift_green",
            "lift_blue", "gamma_red", "gamma_green", "gamma_blue", "gain_red", "gain_green",
            "gain_blue", "curve_luma", "curve_red", "curve_green", "curve_blue", "hsl_keys",
            "lut_path", "lut_intensity", "lut_interpolation", "hdr_enabled", "hdr_operator",
            "hdr_source_peak_nits", "hdr_target_peak_nits"
        ],
    }))
}

/// Applies the grade to a source and writes the graded picture.
pub fn apply(input: &Value) -> R<Value> {
    let grade = Grade::from_json(&document(input)?)?;
    write_graded(input, grade)
}

/// Writes a graded picture from a source.
///
/// The grade is applied to every picture of the source, and the colour the
/// picture is written with is the colour of the target when the picture was
/// brought down out of a high dynamic range, and the colour the source
/// carried when it was not.
fn write_graded(input: &Value, mut grade: Grade) -> R<Value> {
    let source = input
        .get("source")
        .and_then(Value::as_str)
        .ok_or("source is required")?;
    let output = input
        .get("output")
        .and_then(Value::as_str)
        .ok_or("output is required")?;
    let source_path = Path::new(source);
    let output_path = Path::new(output);
    let detected = detect_hdr(source_path)?;
    if let Some(hdr) = grade.hdr.as_mut() {
        if let Some(detected) = detected {
            if hdr.source_transfer.is_none() {
                hdr.source_transfer = Some(detected.transfer);
            }
            if hdr.source_primaries.is_none() {
                hdr.source_primaries = Some(detected.primaries);
            }
            if hdr.auto {
                hdr.enabled = detected.is_hdr;
            }
        }
    }
    let height = input
        .get("height")
        .and_then(Value::as_u64)
        .unwrap_or(0)
        .min(u32::MAX as u64) as u32;
    let bitrate_kbps = input
        .get("bitrate_kbps")
        .and_then(Value::as_u64)
        .unwrap_or(6000)
        .min(u32::MAX as u64) as u32;
    if bitrate_kbps == 0 {
        return Err("The bitrate of the graded picture must be positive".to_string());
    }
    if let Some(parent) = output_path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).map_err(|e| e.to_string())?;
        }
    }
    let mut progress = |_fraction: f32| Ok(());
    let mut grade_pictures = |rgb: &[u8], width: usize, height: usize| {
        grade_rgb24(&grade, rgb, width, height)
    };
    // The colour of the written picture is the colour of the target when
    // the picture was brought down out of a high dynamic range, and the
    // colour the source carried when it was not.
    let colour = match grade.hdr.as_ref() {
        Some(hdr) if hdr.enabled => crate::media_pipeline::mp4::ColourSignalling::high_definition(),
        _ => detected
            .map(|detected| {
                if detected.is_hdr {
                    crate::media_pipeline::mp4::ColourSignalling {
                        primaries: 9,
                        transfer: match detected.transfer {
                            crate::hdr_color::TransferFunction::HybridLogarithmic => 18,
                            _ => 16,
                        },
                        matrix: 9,
                        full_range: false,
                    }
                } else {
                    crate::media_pipeline::mp4::ColourSignalling::high_definition()
                }
            })
            .unwrap_or_else(crate::media_pipeline::mp4::ColourSignalling::high_definition),
    };
    let mut request = crate::media_pipeline::EncodeRequest {
        source: source_path,
        output: output_path,
        height,
        bitrate_kbps,
        tags: crate::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: crate::media_pipeline::cleanup::Cleanup::default(),
        deinterlace: None,
        resampler: crate::media_pipeline::scale::Resampler::Bicubic,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        grade: Some(&mut grade_pictures),
        colour: Some(colour),
        progress: &mut progress,
    };
    let summary = crate::media_pipeline::transcode(&mut request)?;
    Ok(json!({
        "action": "apply",
        "source": source,
        "output": output,
        "summary": summary,
        "grade": grade.to_json(),
        "hdr": hdr_report(&grade, detected),
    }))
}

/// Writes the grade out as a cube table.
pub fn export_lut(input: &Value) -> R<Value> {
    let output = input
        .get("output")
        .and_then(Value::as_str)
        .ok_or("output is required")?;
    let grade = Grade::from_json(&document(input)?)?;
    let size = match input.get("size") {
        None => DEFAULT_CUBE_SIZE,
        Some(value) => table_size(value)? as usize,
    };
    let path = Path::new(output);
    export_cube_file(&grade, path, size)?;
    Ok(json!({
        "action": "export_lut",
        "output": output,
        "size": size,
        "grade": grade.to_json(),
    }))
}

/// The high dynamic range work of a grade, and what the source said.
fn hdr_report(grade: &Grade, detected: Option<DetectedHdr>) -> Value {
    let source = detected.map(|detected| {
        json!({
            "transfer": match detected.transfer {
                TransferFunction::StandardDefinition => "bt601",
                TransferFunction::HighDefinition => "bt709",
                TransferFunction::PerceptualQuantiser => "pq",
                TransferFunction::HybridLogarithmic => "hlg",
            },
            "primaries": match detected.primaries {
                ColourSpace::StandardDefinition => "bt601",
                ColourSpace::HighDefinition => "bt709",
                ColourSpace::WideGamut => "bt2020",
            },
            "is_hdr": detected.is_hdr,
        })
    });
    let applied = grade.hdr.as_ref().map(|hdr| {
        let mut report = hdr.to_json();
        if let Some(object) = report.as_object_mut() {
            object.insert("output".into(), json!("high definition range"));
        }
        report
    });
    json!({"source": source, "applied": applied})
}

/// The operation of the module.
///
/// The action names what the caller wants: a description of the grade, a
/// graded picture, or the grade written out as a cube table.
pub fn operation(input: &Value) -> R<Value> {
    let action = input
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("describe");
    match action {
        "describe" => describe(input),
        "apply" => apply(input),
        "export_lut" => export_lut(input),
        other => Err(format!("There is no colour grading action called {other}")),
    }
}

/// The description of the grade, read out of the fields of a request.
///
/// A request may name a file that holds a description of the grade, and the
/// fields of the request are laid over it, so a request may set one field of
/// a grade that a file holds whole.
fn document(input: &Value) -> R<Value> {
    let mut document = match input.get("settings").and_then(Value::as_str) {
        None => Value::Object(Map::new()),
        Some(path) => {
            let text = std::fs::read_to_string(path)
                .map_err(|error| format!("The grade settings at {path} could not be read: {error}"))?;
            serde_json::from_str(&text)
                .map_err(|error| format!("The grade settings at {path} are not valid: {error}"))?
        }
    };
    let Some(fields) = input.as_object() else {
        return Ok(document);
    };
    for (key, value) in fields {
        if matches!(
            key.as_str(),
            "settings" | "source" | "output" | "action" | "id" | "size" | "height" | "bitrate_kbps"
        ) {
            continue;
        }
        document[key] = value.clone();
    }
    Ok(document)
}

/// The number a field carries, when it carries one.
fn number(value: &Value, key: &str) -> R<Option<f64>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(number)) => number
            .as_f64()
            .map(Some)
            .ok_or_else(|| format!("The {key} of the grade is not a number")),
        Some(_) => Err(format!("The {key} of the grade is not a number")),
    }
}

/// One wheel of the three-way grading.
fn wheel(value: Option<&Value>, default: Wheel) -> R<Wheel> {
    let Some(value) = value else {
        return Ok(default);
    };
    Ok(Wheel {
        red: number(value, "red")?.unwrap_or(default.red),
        green: number(value, "green")?.unwrap_or(default.green),
        blue: number(value, "blue")?.unwrap_or(default.blue),
    })
}

/// One wheel of the three-way grading, read out of the fields that name it.
fn wheel_fields(value: &Value, name: &str, default: Wheel) -> R<Wheel> {
    Ok(Wheel {
        red: number(value, &format!("{name}_red"))?.unwrap_or(default.red),
        green: number(value, &format!("{name}_green"))?.unwrap_or(default.green),
        blue: number(value, &format!("{name}_blue"))?.unwrap_or(default.blue),
    })
}

/// A field of a description, read as the value it holds.
///
/// A field that holds text is read as the value that text describes, so a
/// setting that keeps a list as text can be named in a request as well.
fn parsed_field(value: &Value, key: &str) -> R<Option<Value>> {
    match value.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(text)) => {
            let parsed = serde_json::from_str::<Value>(text).map_err(|error| {
                format!("The {key} of the grade does not hold a value: {error}")
            })?;
            Ok(Some(parsed))
        }
        Some(other) => Ok(Some(other.clone())),
    }
}

/// The secondary keys, read out of the field that names them.
fn keys_field(value: &Value, key: &str) -> R<Option<Vec<Value>>> {
    let Some(field) = parsed_field(value, key)? else {
        return Ok(None);
    };
    let list = field
        .as_array()
        .ok_or_else(|| format!("The {key} of the grade is a list of keys"))?;
    Ok(Some(list.clone()))
}

/// The tone mapping, read out of the fields that name it.
fn hdr_fields(value: &Value) -> R<Option<HdrToneMap>> {
    let mut tone = HdrToneMap::default();
    let mut named = false;
    if let Some(mode) = value.get("hdr_enabled").and_then(Value::as_str) {
        named = true;
        match mode {
            "auto" => {
                tone.auto = true;
                tone.enabled = false;
            }
            "on" => {
                tone.auto = false;
                tone.enabled = true;
            }
            "off" => {
                tone.auto = false;
                tone.enabled = false;
            }
            other => return Err(format!("There is no tone mapping mode called {other}")),
        }
    }
    let mut described = Map::new();
    for (field, name) in [
        ("hdr_operator", "operator"),
        ("hdr_source_peak_nits", "source_peak_nits"),
        ("hdr_target_peak_nits", "target_peak_nits"),
        ("hdr_source_transfer", "source_transfer"),
        ("hdr_source_primaries", "source_primaries"),
    ] {
        if let Some(entry) = value.get(field) {
            described.insert(name.to_owned(), entry.clone());
            named = true;
        }
    }
    if !described.is_empty() {
        let read = HdrToneMap::from_json(&Value::Object(described))?;
        tone.operator = read.operator;
        tone.source_peak_nits = read.source_peak_nits;
        tone.target_peak_nits = read.target_peak_nits;
        tone.source_transfer = read.source_transfer;
        tone.source_primaries = read.source_primaries;
    }
    Ok(if named { Some(tone) } else { None })
}

/// One tone curve, read out of a list of control points.
fn curve(value: Option<&Value>, default: &ToneCurve) -> R<ToneCurve> {
    let Some(value) = value else {
        return Ok(default.clone());
    };
    let points = value
        .as_array()
        .ok_or("A tone curve is a list of control points")?;
    let mut built = Vec::with_capacity(points.len());
    for point in points {
        let pair = point
            .as_array()
            .ok_or("A control point of a tone curve is a pair of numbers")?;
        if pair.len() != 2 {
            return Err("A control point of a tone curve is a pair of numbers".to_string());
        }
        let position = pair[0]
            .as_f64()
            .ok_or("A control point of a tone curve is a pair of numbers")?;
        let value = pair[1]
            .as_f64()
            .ok_or("A control point of a tone curve is a pair of numbers")?;
        built.push(CurvePoint { position, value });
    }
    ToneCurve::through(built)
}

/// The description of one tone curve.
fn curve_json(curve: &ToneCurve) -> Value {
    Value::Array(
        curve
            .points
            .iter()
            .map(|point| json!([point.position, point.value]))
            .collect::<Vec<Value>>(),
    )
}

/// One secondary key, read out of its description.
fn key(value: &Value) -> R<Key> {
    let range = HslRange {
        hue_low: number(value, "hue_low")?.unwrap_or(0.0),
        hue_high: number(value, "hue_high")?.unwrap_or(360.0),
        hue_softness: number(value, "hue_softness")?.unwrap_or(0.0),
        saturation_low: number(value, "saturation_low")?.unwrap_or(0.0),
        saturation_high: number(value, "saturation_high")?.unwrap_or(1.0),
        saturation_softness: number(value, "saturation_softness")?.unwrap_or(0.0),
        luminance_low: number(value, "luminance_low")?.unwrap_or(0.0),
        luminance_high: number(value, "luminance_high")?.unwrap_or(1.0),
        luminance_softness: number(value, "luminance_softness")?.unwrap_or(0.0),
    };
    let correction = KeyCorrection {
        hue_turn: number(value, "hue_turn")?.unwrap_or(0.0),
        saturation: number(value, "saturation")?.unwrap_or(1.0),
        luminance: number(value, "luminance")?.unwrap_or(1.0),
    };
    Ok(Key { range, correction })
}

/// The description of one secondary key.
fn key_json(key: &Key) -> Value {
    json!({
        "hue_low": key.range.hue_low,
        "hue_high": key.range.hue_high,
        "hue_softness": key.range.hue_softness,
        "saturation_low": key.range.saturation_low,
        "saturation_high": key.range.saturation_high,
        "saturation_softness": key.range.saturation_softness,
        "luminance_low": key.range.luminance_low,
        "luminance_high": key.range.luminance_high,
        "luminance_softness": key.range.luminance_softness,
        "hue_turn": key.correction.hue_turn,
        "saturation": key.correction.saturation,
        "luminance": key.correction.luminance,
    })
}

/// The colour values of a picture, as the numbers the engine works on.
fn frame_to_f32(frame: &Frame) -> Vec<f32> {
    let count = frame.width * frame.height;
    let mut out = Vec::with_capacity(count * 3);
    for index in 0..count {
        out.push(frame.red[index] as f32 / 65535.0);
        out.push(frame.green[index] as f32 / 65535.0);
        out.push(frame.blue[index] as f32 / 65535.0);
    }
    out
}

/// A picture, built from the colour values the engine worked on.
fn frame_from_f32(samples: &[f32], width: usize, height: usize) -> Frame {
    let count = width * height;
    let mut red = Vec::with_capacity(count);
    let mut green = Vec::with_capacity(count);
    let mut blue = Vec::with_capacity(count);
    for index in 0..count {
        red.push(to_sample(samples[index * 3] as f64));
        green.push(to_sample(samples[index * 3 + 1] as f64));
        blue.push(to_sample(samples[index * 3 + 2] as f64));
    }
    Frame {
        width,
        height,
        red,
        green,
        blue,
    }
}

/// The sixteen bit sample a colour value is held on.
fn to_sample(value: f64) -> u16 {
    let value = if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        0.0
    };
    (value * 65535.0).round() as u16
}
