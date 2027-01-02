//! File and folder delivery through the recording engine. A profile describes
//! output intent only. Resource policy is resolved by the shared sink.
//!
//! Conversion chapters and timeline markers leave the operation as sidecars
//! in one of four formats: the standard XML timeline plus JSON manifest pair,
//! the JSON manifest alone, a streamed CSV marker table, or an edit decision
//! list built on the shared [`timeline_edl`] marker model. The
//! [`Request::export_format`] field picks the format,
//! [`Request::csv_delimiter`] the CSV delimiter and
//! [`Request::export_frame_rate`] the clock an EDL is written on.
use crate::container_recording::{
    ContainerEncodeOptions, RecordingAudioCodec, RecordingContainer, RecordingVideoCodec,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::{
    fs,
    path::{Path, PathBuf},
};
mod ingest;
mod marker_export;
mod transcode;
type R<T> = Result<T, String>;

/// The sidecar format a conversion job publishes its markers in.
///
/// [`ExportFormat::Xml`] keeps the standard XML interchange timeline plus JSON
/// manifest pair; [`ExportFormat::Json`] publishes the manifest alone;
/// [`ExportFormat::Csv`] streams every marker as one row of a flat table;
/// [`ExportFormat::Edl`] writes an edit decision list on top of the shared
/// [`crate::timeline_edl`] marker model.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ExportFormat {
    Xml,
    Json,
    Csv,
    Edl,
}

impl ExportFormat {
    pub(crate) fn parse(value: &str) -> R<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "xml" => Ok(Self::Xml),
            "json" => Ok(Self::Json),
            "csv" => Ok(Self::Csv),
            "edl" => Ok(Self::Edl),
            _ => Err(format!(
                "Unknown marker export format {value:?}; use xml, json, csv or edl"
            )),
        }
    }

    /// The published sidecar name this format writes.
    pub(crate) fn published_name(self) -> &'static str {
        match self {
            Self::Xml => "xml",
            Self::Json => "ingest.json",
            Self::Csv => "csv",
            Self::Edl => "edl",
        }
    }

    /// The extension a batch export plans its outputs with. It is the last
    /// part of the published name, so the published name is derived from the
    /// planned path by replacing its extension.
    pub(crate) fn planned_extension(self) -> &'static str {
        match self {
            Self::Xml => "xml",
            Self::Json => "json",
            Self::Csv => "csv",
            Self::Edl => "edl",
        }
    }

    /// The published sidecar path for the media file at `out`.
    ///
    /// The output may already carry the published name — a batch export
    /// plans its outputs by this rule and a caller may name one
    /// explicitly — so a path that already ends in the published name keeps
    /// it rather than gaining the name twice.
    pub(crate) fn sidecar_path(self, out: &Path) -> PathBuf {
        let name = self.published_name();
        let suffix = format!(".{name}");
        if out
            .file_name()
            .is_some_and(|file| file.to_string_lossy().ends_with(&suffix))
        {
            return out.to_owned();
        }
        out.with_extension(name)
    }

    /// The published manifest path for the media file at `out`. The XML
    /// format publishes the manifest beside its timeline and the JSON
    /// format publishes the manifest alone.
    pub(crate) fn manifest_path(out: &Path) -> PathBuf {
        Self::Json.sidecar_path(out)
    }

    /// Whether this format publishes an `xmeml` version 5 XML timeline whose
    /// edit units must fit the 32-bit XML integer range (`0..=4_294_967_295`).
    pub(crate) fn uses_xml_units(self) -> bool {
        matches!(self, Self::Xml)
    }
}

/// A frame rate written either as an integer or as a `[numerator,
/// denominator]` pair. The pair form is the shape the `cfr` override
/// accepts; the scalar form spares command line users the brackets.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct FrameRate(pub(crate) (u32, u32));

impl<'de> Deserialize<'de> for FrameRate {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: serde::Deserializer<'de>,
    {
        struct FrameRateVisitor;
        impl<'de> serde::de::Visitor<'de> for FrameRateVisitor {
            type Value = FrameRate;

            fn expecting(&self, formatter: &mut std::fmt::Formatter) -> std::fmt::Result {
                formatter.write_str(
                    "a frame rate as an integer or a [numerator, denominator] pair",
                )
            }

            fn visit_u64<E>(self, value: u64) -> Result<Self::Value, E>
            where
                E: serde::de::Error,
            {
                let num =
                    u32::try_from(value).map_err(|_| E::custom("the frame rate exceeds 32 bits"))?;
                if num == 0 {
                    return Err(E::custom("A positive frame rate is required"));
                }
                Ok(FrameRate((num, 1)))
            }

            fn visit_seq<A>(self, mut seq: A) -> Result<Self::Value, A::Error>
            where
                A: serde::de::SeqAccess<'de>,
            {
                let positive = |value: u32| (value > 0).then_some(value);
                let zero = || serde::de::Unexpected::Other("zero");
                let num = seq
                    .next_element::<u32>()?
                    .and_then(positive)
                    .ok_or_else(|| <A::Error as serde::de::Error>::invalid_value(zero(), &self))?;
                let den = seq
                    .next_element::<u32>()?
                    .and_then(positive)
                    .ok_or_else(|| <A::Error as serde::de::Error>::invalid_value(zero(), &self))?;
                if seq.next_element::<serde::de::IgnoredAny>()?.is_some() {
                    return Err(<A::Error as serde::de::Error>::invalid_length(3, &self));
                }
                Ok(FrameRate((num, den)))
            }
        }
        deserializer.deserialize_any(FrameRateVisitor)
    }
}

pub const GOALS: [(&str, &str); 4] = [
    ("edit", "Edit in NLE"),
    ("archive", "Keep an archive"),
    ("share", "Share a video"),
    ("broadcast", "Broadcast replay"),
];

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Stem {
    pub name: String,
    pub track: usize,
    #[serde(default)]
    pub channels: Vec<usize>,
    #[serde(default)]
    pub offset_ms: i64,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    pub codec: String,
    pub container: String,
    pub rate_control: String,
    pub target_kbps: u32,
    pub max_kbps: u32,
    pub quantizer: u8,
    pub keyframe_interval: u32,
    pub cfr: Option<(u32, u32)>,
    pub drop_frame: Option<bool>,
    pub sidecars: bool,
    pub detect_scenes: bool,
    pub audio_offset_ms: i64,
    pub drift_ppm: i32,
    pub stems: Vec<Stem>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_codec: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_bit_depth: Option<u16>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_bitrate_kbps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub audio_sample_rate: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub buffer_size_kbps: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub multipass: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scene_threshold: Option<u32>,
}

impl Default for Profile {
    fn default() -> Self {
        Self {
            codec: "prores_hq".into(),
            container: "mov".into(),
            rate_control: "intra".into(),
            target_kbps: 16000,
            max_kbps: 24000,
            quantizer: 18,
            keyframe_interval: 60,
            cfr: None,
            drop_frame: None,
            sidecars: true,
            detect_scenes: true,
            audio_offset_ms: 0,
            drift_ppm: 0,
            stems: vec![],
            audio_codec: None,
            audio_bit_depth: None,
            audio_bitrate_kbps: None,
            audio_sample_rate: None,
            buffer_size_kbps: None,
            multipass: None,
            scene_threshold: None,
        }
    }
}
fn builtin(id: &str) -> Option<Profile> {
    let mut p = Profile::default();
    match id {
        "edit" => {}
        "archive" => {
            p.codec = "ffv1".into();
            p.container = "mkv".into();
            p.sidecars = false;
            p.detect_scenes = false;
        }
        "share" | "broadcast" => {
            p.codec = "h264".into();
            p.container = "mp4".into();
            p.sidecars = false;
            p.detect_scenes = false;
            p.rate_control = if id == "share" { "vbr_2pass" } else { "cbr" }.into();
            if id == "broadcast" {
                p.max_kbps = p.target_kbps;
            }
        }
        _ => return None,
    }
    Some(p)
}

pub fn check_text(value: &str) -> R<()> {
    if value.trim().is_empty()
        || value
            .chars()
            .any(|c| c.is_control() || matches!(c, '\u{fffe}' | '\u{ffff}'))
    {
        Err("Names and marker labels must contain readable text".into())
    } else {
        Ok(())
    }
}

impl Profile {
    pub fn validate(&self) -> R<()> {
        let avc = matches!(self.codec.as_str(), "h264" | "h264_intra");
        let valid = match self.codec.as_str() {
            "h264" | "h264_intra" => matches!(self.container.as_str(), "mp4" | "mov" | "mkv"),
            "prores_proxy" | "prores_lt" | "prores_422" | "prores_hq" | "dnxhr_hq" => {
                self.container == "mov"
            }
            "ffv1" => matches!(self.container.as_str(), "mov" | "mkv"),
            _ => false,
        };
        if !valid {
            return Err(format!(
                "Unsupported video codec/container: {} / {}",
                self.codec, self.container
            ));
        }
        match self.rate_control.as_str() {
            "intra" if !avc => {}
            "vbr_1pass" | "vbr_2pass" if avc => {
                if self.max_kbps < self.target_kbps {
                    return Err("VBR max_kbps must be at least target_kbps".into());
                }
                if self.codec == "h264_intra" && self.rate_control == "vbr_2pass" {
                    return Err("Two-pass VBR needs inter-frame H.264".into());
                }
            }
            "cqp" | "crf" if avc => {}
            "cbr" if avc && self.max_kbps == self.target_kbps => {}
            _ => return Err("Use intra for mezzanine codecs, or VBR, CQP, CRF or CBR (equal target and maximum) for H.264".into()),
        }
        if self.target_kbps == 0
            || self.max_kbps == 0
            || self.quantizer > 51
            || self.keyframe_interval == 0
        {
            return Err(
                "Bitrates and keyframe interval must be positive, and quantizer must be 0–51"
                    .into(),
            );
        }
        if let Some(ref ac) = self.audio_codec {
            if !matches!(
                ac.trim().to_ascii_lowercase().as_str(),
                "auto" | "aac" | "pcm" | "flac" | "ac3"
            ) {
                return Err(format!("Unsupported audio_codec {ac:?}"));
            }
        }
        if let Some(depth) = self.audio_bit_depth {
            if !matches!(depth, 16 | 24) {
                return Err("audio_bit_depth must be 16 or 24".into());
            }
        }
        if self.audio_bitrate_kbps == Some(0)
            || self.audio_sample_rate == Some(0)
            || self.buffer_size_kbps == Some(0)
        {
            return Err(
                "audio_bitrate_kbps, audio_sample_rate and buffer_size_kbps must be positive"
                    .into(),
            );
        }
        if let Some(ref mp) = self.multipass {
            if !matches!(
                mp.trim().to_ascii_lowercase().as_str(),
                "full_res" | "quarter_res" | "two_pass"
            ) {
                return Err(format!("Unsupported multipass mode {mp:?}"));
            }
        }
        if let Some(th) = self.scene_threshold {
            if !(1..=255).contains(&th) {
                return Err("scene_threshold must be 1–255".into());
            }
        }
        if let Some(fps) = self.cfr {
            ingest::Clock::new(fps, self.drop_frame)?;
        }
        if self.drift_ppm <= -1_000_000 {
            return Err("Audio drift must be greater than -1000000 ppm (positive playback clock)".into());
        }
        let mut names = std::collections::HashSet::new();
        for stem in &self.stems {
            check_text(&stem.name)?;
            if stem.track == 0
                || stem.channels.contains(&0)
                || !names.insert(stem.name.to_lowercase())
            {
                return Err(format!(
                    "Invalid stem {:?}: use unique names and one-based track/channel numbers",
                    stem.name
                ));
            }
        }
        Ok(())
    }
    pub(crate) fn resolved_audio_codec(&self) -> RecordingAudioCodec {
        match self
            .audio_codec
            .as_deref()
            .map(str::trim)
            .map(str::to_ascii_lowercase)
            .as_deref()
        {
            Some("pcm") => RecordingAudioCodec::Pcm,
            Some("aac") => RecordingAudioCodec::Aac,
            Some("flac") => RecordingAudioCodec::Flac,
            Some("ac3") => RecordingAudioCodec::Ac3,
            _ => {
                if self.container == "mp4" {
                    RecordingAudioCodec::Aac
                } else {
                    RecordingAudioCodec::Pcm
                }
            }
        }
    }
    fn options(&self, w: usize, h: usize, clock: ingest::Clock) -> R<ContainerEncodeOptions> {
        let container = RecordingContainer::parse(&self.container).ok_or("Invalid container")?;
        let mut o = ContainerEncodeOptions::basic_default(
            container,
            w,
            h,
            clock.fps,
            self.target_kbps,
            None,
        );
        o.video_codec = if self.codec == "dnxhr_hq" {
            RecordingVideoCodec::DnxHrHq
        } else {
            RecordingVideoCodec::parse_for_container(&self.codec, container)?
        };
        o.rate_control = self.rate_control.clone();
        o.max_bitrate_kbps =
            (!matches!(self.rate_control.as_str(), "cqp" | "intra")).then_some(self.max_kbps);
        o.buffer_size_kbps = self.buffer_size_kbps;
        o.qp_crf = self.quantizer;
        o.keyframe_interval_frames = self.keyframe_interval;
        o.two_pass = self.rate_control == "vbr_2pass";
        if let Some(ref mp) = self.multipass {
            o.multipass = mp.clone();
        }
        o.audio_codec = self.resolved_audio_codec();
        o.audio_bit_depth = self.audio_bit_depth.unwrap_or(24);
        if let Some(abr) = self.audio_bitrate_kbps {
            o.audio_bitrate_kbps = abr;
        }
        if let Some(sr) = self.audio_sample_rate {
            o.target_sample_rate_hz = Some(sr);
        }
        Ok(o)
    }
}

fn directory() -> PathBuf {
    crate::queue::home().join("conversion-profiles")
}
fn profile_file(id: &str) -> R<PathBuf> {
    if id.is_empty()
        || id.len() > 80
        || !id
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return Err("Profile names use 1–80 letters, digits, hyphens or underscores".into());
    }
    Ok(directory().join(format!("preset-{}.json", id.to_ascii_lowercase())))
}
pub fn load(id: &str) -> R<Profile> {
    if let Some(p) = builtin(id) {
        return Ok(p);
    }
    let text =
        fs::read_to_string(profile_file(id)?).map_err(|e| format!("Load profile {id}: {e}"))?;
    let p: Profile = serde_json::from_str(&text).map_err(|e| e.to_string())?;
    p.validate()?;
    Ok(p)
}
pub fn save(id: &str, p: &Profile) -> R<()> {
    p.validate()?;
    let path = profile_file(id)?;
    if builtin(&id.to_ascii_lowercase()).is_some() {
        return Err("Choose a custom name to save a built-in goal".into());
    }
    fs::create_dir_all(directory()).map_err(|e| e.to_string())?;
    crate::queue::save(
        &path,
        &serde_json::to_string_pretty(p).map_err(|e| e.to_string())?,
    )
}

pub fn properties() -> Value {
    let marker = json!({"type":"object","additionalProperties":false,
        "required":["kind","frame","label"],"properties":{
        "kind":{"type":"string","enum":["chapter","cut","scene"]},"label":{"type":"string"},
        "frame":{"type":"integer","minimum":0},"end_frame":{"type":"integer","minimum":1}}});
    let stem = json!({"type":"object","additionalProperties":false,
        "required":["name","track"],"properties":{"name":{"type":"string"},
        "track":{"type":"integer","minimum":1},"offset_ms":{"type":"integer"},
        "channels":{"type":"array","items":{"type":"integer","minimum":1}}}});
    let fields = json!({
        "codec":{"type":"string","enum":["h264","h264_intra","prores_proxy","prores_lt","prores_422","prores_hq","dnxhr_hq","ffv1"]},
        "container":{"type":"string","enum":["mp4","mov","mkv"]},
        "rate_control":{"type":"string","enum":["intra","cqp","crf","cbr","vbr_1pass","vbr_2pass"]},
        "target_kbps":{"type":"integer","minimum":1},
        "max_kbps":{"type":"integer","minimum":1},
        "quantizer":{"type":"integer","minimum":0,"maximum":51},
        "keyframe_interval":{"type":"integer","minimum":1},
        "cfr":{"type":["array","null"],"minItems":2,"maxItems":2,"items":{"type":"integer","minimum":1}},
        "drop_frame":{"type":["boolean","null"]},
        "detect_scenes":{"type":"boolean"},"sidecars":{"type":"boolean"},
        "audio_offset_ms":{"type":"integer"},"drift_ppm":{"type":"integer"},
        "stems":{"type":"array","items":stem},
        "audio_codec":{"type":["string","null"],"enum":["auto","aac","pcm","flac","ac3",null]},
        "audio_bit_depth":{"type":["integer","null"],"enum":[16,24,null]},
        "audio_bitrate_kbps":{"type":["integer","null"],"minimum":1},
        "audio_sample_rate":{"type":["integer","null"],"minimum":1},
        "buffer_size_kbps":{"type":["integer","null"],"minimum":1},
        "multipass":{"type":["string","null"],"enum":["full_res","quarter_res","two_pass",null]},
        "scene_threshold":{"type":["integer","null"],"minimum":1,"maximum":255}
    });
    let mut document = json!({
        "input":{"type":["object","string"]},
        "action":{"type":"string","enum":["list","save","load","validate","apply","export"]},
        "profile":{"type":"string"},"name":{"type":"string"},
        "source":{"type":"string"},"output":{"type":"string"},"reference":{"type":"string"},
        "markers":{"type":"array","items":marker},
        "start_frame":{"type":"integer","minimum":0},
        "workers":{"type":["integer","null"],"minimum":0},
        "export_format":{"type":["string","null"],"enum":["xml","json","csv","edl",null],"description":"The sidecar format the export publishes: the standard XML timeline plus JSON manifest pair, the JSON manifest alone, a streamed CSV table or an edit decision list."},
        "csv_delimiter":{"type":["string","null"],"description":"The CSV field separator: comma, semicolon, tab or pipe, or any single character other than double quote or control characters."},
        "export_frame_rate":{"type":["integer","array","null"],"minimum":1,"minItems":2,"maxItems":2,"items":{"type":"integer","minimum":1}},
        "overrides":{"type":"object","additionalProperties":false,"properties":fields.clone()}
    });
    document["completion"] = crate::completion_actions::plan_schema();
    // The operations GUI names these controls flat and the payload nests them
    // under `overrides`. Publish both forms so a flat control name is a
    // genuine request field; the engine hoists flat keys back into the nested
    // form before it parses.
    for (key, schema) in fields.as_object().expect("the override fields are an object") {
        document[key.clone()] = schema.clone();
    }
    document
}

/// The override control names the engine accepts both flat at the request
/// root and nested under `overrides`. Derived from the published schema so
/// the two forms can never drift apart.
fn flat_override_keys() -> Vec<String> {
    properties()["overrides"]["properties"]
        .as_object()
        .expect("the override fields are an object")
        .keys()
        .cloned()
        .collect()
}

/// Moves flat override control names into the nested `overrides` object so a
/// published flat field reaches the engine the same way the GUI payload
/// does. A nested value for the same key wins, and `"auto"` or blank choice
/// values keep the profile's own setting just like the Operations panel.
fn hoist_flat_overrides(value: &mut Value) {
    let Some(root) = value.as_object_mut() else {
        return;
    };
    let mut nested = match root.get("overrides") {
        Some(Value::Object(map)) => map.clone(),
        _ => Map::new(),
    };
    let mut moved = false;
    for key in flat_override_keys() {
        if let Some(flat) = root.remove(&key) {
            if matches!(
                key.as_str(),
                "codec" | "container" | "rate_control" | "multipass" | "audio_codec"
            ) && flat
                .as_str()
                .is_some_and(|s| s.trim().is_empty() || s.eq_ignore_ascii_case("auto"))
            {
                continue;
            }
            moved = true;
            nested.entry(key).or_insert(flat);
        }
    }
    if moved {
        root.insert("overrides".into(), Value::Object(nested));
    }
}
pub fn validate_defaults(values: &Map<String, Value>) -> R<()> {
    if values.is_empty() {
        return Ok(());
    }
    if values.len() != 1 {
        return Err("Only a default profile may be persisted here".into());
    }
    profile_file(
        values
            .get("profile")
            .and_then(Value::as_str)
            .ok_or("Expected a profile name")?,
    )?;
    Ok(())
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Request {
    action: String,
    profile: Option<String>,
    name: Option<String>,
    overrides: Map<String, Value>,
    source: Option<PathBuf>,
    output: Option<PathBuf>,
    reference: Option<PathBuf>,
    markers: Vec<ingest::Marker>,
    start_frame: u64,
    workers: Option<usize>,
    /// The marker sidecar format: `xml` (the default, the standard XML
    /// timeline plus JSON manifest pair), `json` (the manifest alone), `csv`
    /// (a streamed marker table) or `edl` (an edit decision list).
    export_format: Option<String>,
    /// The CSV delimiter: `comma`, `semicolon`, `tab` or `pipe`, or any
    /// single character other than double quote or control characters. Only
    /// read when the format is `csv`.
    csv_delimiter: Option<String>,
    /// The clock an EDL is written on, as an integer or a
    /// `[numerator, denominator]` pair. Defaults to the conversion clock.
    /// Only read when the format is `edl`.
    export_frame_rate: Option<FrameRate>,
}

impl Request {
    /// The marker export format the request asks for, defaulting to the
    /// long-standing XML pair.
    fn export_format(&self) -> R<ExportFormat> {
        match self.export_format.as_deref() {
            None => Ok(ExportFormat::Xml),
            Some(value) => ExportFormat::parse(value),
        }
    }
}

/// Resolve batch concurrency for folder conversion from an optional explicit
/// per-request worker count, runtime settings (`DISC_SEQUENTIAL`,
/// `--parallel-encodes`, `DISC_PARALLEL_ENCODES`, `compute.parallel_encodes`),
/// and active R16 memory budget mode (YOLO lifts the default to all usable
/// CPU cores, while Standard/Performance honor the bounded multicore baseline).
pub(crate) fn resolve_batch_workers(requested: Option<usize>, item_count: usize) -> usize {
    if let Some(count) = requested.filter(|&count| count > 0) {
        return count;
    }
    let _ = crate::engine_cli::sync_memory_budget_settings();
    let extra = crate::queue::Config::load().extra;
    if crate::overrides::resolve_sequential(&extra).value {
        return 1;
    }
    let resolved = crate::overrides::resolve_parallel_encodes(&extra);
    if matches!(
        resolved.source,
        crate::overrides::OverrideSource::Cli(_) | crate::overrides::OverrideSource::Env(_)
    ) {
        return resolved.value as usize;
    }
    if let Ok(reg) = crate::engine_cli::runtime_settings() {
        if let Ok(n) = reg.get_int("compute.parallel_encodes") {
            if n > 0 {
                return n as usize;
            }
        }
    }
    if resolved.source == crate::overrides::OverrideSource::Gui {
        return resolved.value as usize;
    }
    let policy = crate::memory_budget::shared_system_policy();
    policy
        .runtime_limits()
        .parallel_encodes
        .max(1)
        .min(item_count.max(1))
}

pub fn operation(value: &Value, mut progress: impl FnMut(f32, String) -> R<()>) -> R<Value> {
    if value.get("completion").is_some() {
        return crate::completion_actions::convert(value, &mut progress, &|| false);
    }
    convert_request(value, progress)
}

pub(crate) fn convert_request(value: &Value, mut progress: impl FnMut(f32, String) -> R<()>) -> R<Value> {
    let mut request = value.clone();
    hoist_flat_overrides(&mut request);
    let req: Request =
        serde_json::from_value(request).map_err(|e| format!("Conversion profiles: {e}"))?;
    let action = req.action.as_str();
    if [&req.source, &req.output, &req.reference]
        .into_iter()
        .flatten()
        .any(|path| path.as_os_str().to_string_lossy().trim().is_empty())
    {
        return Err("File and folder paths cannot be blank".into());
    }
    let job = matches!(action, "apply" | "export");
    if !job
        && (req.source.is_some()
            || req.output.is_some()
            || req.reference.is_some()
            || !req.markers.is_empty()
            || req.start_frame != 0)
        || !job
            && (req.export_format.is_some()
                || req.csv_delimiter.is_some()
                || req.export_frame_rate.is_some())
        || !job && req.workers.is_some()
        || action != "save" && req.name.is_some()
        || matches!(action, "list" | "" | "load") && !req.overrides.is_empty()
    {
        return Err("Unexpected conversion fields for this action".into());
    }
    // Validate the marker export request fields once, before any media work.
    let export_format = req.export_format()?;
    if let Some(delimiter) = req.csv_delimiter.as_deref() {
        marker_export::parse_csv_delimiter(delimiter)?;
    }
    if matches!(action, "list" | "") {
        let mut custom = Vec::new();
        match fs::read_dir(directory()) {
            Ok(entries) => {
                for entry in entries {
                    let name = entry.map_err(|e| e.to_string())?.file_name();
                    if let Some(id) = name
                        .to_str()
                        .and_then(|s| s.strip_prefix("preset-"))
                        .and_then(|s| s.strip_suffix(".json"))
                    {
                        custom.push(id.to_owned());
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {}
            Err(e) => return Err(e.to_string()),
        }
        custom.sort();
        let goals: Vec<_> = GOALS
            .iter()
            .map(|(id, label)| json!({"id":id,"label":label,"profile":builtin(id)}))
            .collect();
        return Ok(json!({"goals":goals,"saved":custom}));
    }
    let id = req.profile.as_deref().unwrap_or("edit");
    let mut raw = json!(load(id)?);
    raw.as_object_mut().unwrap().extend(req.overrides.clone());
    let p: Profile = serde_json::from_value(raw).map_err(|e| e.to_string())?;
    p.validate()?;
    match action {
        "load" | "validate" => Ok(json!({"name":id,"profile":p})),
        "save" => {
            let name = req.name.as_deref().ok_or("save requires a name")?;
            save(name, &p)?;
            Ok(json!({"name":name,"profile":p}))
        }
        "apply" | "export" => {
            if action == "export"
                && req.overrides.get("sidecars").and_then(Value::as_bool) == Some(false)
            {
                return Err(
                    "Export publishes marker sidecars; omit sidecars=false or use apply to convert without sidecars"
                        .into(),
                );
            }
            let src = req
                .source
                .as_deref()
                .ok_or("Specify a source file or folder")?;
            if !src.exists() {
                let error = Err(format!("Source does not exist: {}", src.display()));
                if action == "apply" { disc_library::job_notifications::conversion(src, &error); }
                return error;
            }
            if action == "export"
                && (req.reference.is_some()
                    || !p.stems.is_empty()
                    || p.audio_offset_ms != 0
                    || p.drift_ppm != 0
                    || p.cfr.is_some())
            {
                return Err("Use apply for retiming or audio changes".into());
            }
            let output = req
                .output
                .as_deref()
                .or_else(|| (action == "export").then_some(src))
                .ok_or("apply requires output")?;
            if src.is_file() {
                return transcode::run(src, output, &p, &req, |f| {
                    progress(f, src.display().to_string())
                });
            }
            if output.exists() && !output.is_dir() {
                return Err("Batch output must be a folder".into());
            }
            let mut sources = vec![];
            for entry in fs::read_dir(src).map_err(|e| e.to_string())? {
                let path = entry.map_err(|e| e.to_string())?.path();
                if path.is_file() && crate::file_convert::is_convertible_input(&path) {
                    sources.push(path);
                }
            }
            if sources.is_empty() {
                return Err("No convertible sources in folder".into());
            }
            sources.sort();
            // A folder export publishes one sidecar per movie next to it, or
            // inside the requested output folder; an apply publishes the
            // converted movies themselves.
            let planned_outputs = if action == "export" {
                batch_output_paths(&sources, output, export_format.planned_extension())
            } else {
                batch_output_paths(&sources, output, &p.container)
            };
            let (results, errors, worker_count) =
                run_batch(&sources, &planned_outputs, &p, &req, progress)?;
            let receipt = if action == "export" {
                json!({"exported":results.len(),"failed":errors.len(),"workers":worker_count,"outputs":results,"errors":errors})
            } else {
                json!({"converted":results.len(),"failed":errors.len(),"workers":worker_count,"outputs":results,"errors":errors})
            };
            Ok(receipt)
        }
        _ => Err(format!("Unknown conversion profile action {action:?}")),
    }
}

/// Apply a profile to exactly the newly published outputs, never to unrelated
/// siblings of a recording or to a previous conversion in the same folder.
pub(crate) fn apply_published(
    sources: &[PathBuf],
    output: &Path,
    profile: &str,
    workers: Option<usize>,
    mut check: impl FnMut() -> R<()>,
) -> R<Value> {
    let p = load(profile)?;
    let req = Request { action: "apply".into(), workers, ..Default::default() };
    let planned_outputs = batch_output_paths(sources, output, &p.container);
    let (results, errors, worker_count) =
        run_batch(sources, &planned_outputs, &p, &req, |_, _| check())?;
    Ok(
        json!({"converted":results.len(),"failed":errors.len(),"workers":worker_count,"outputs":results,"errors":errors}),
    )
}

/// Run one conversion or marker export job over a sorted batch of sources.
///
/// A single source runs on the calling thread; a larger batch is spread over
/// the workers `resolve_batch_workers` resolves, so the automatic multicore
/// default applies unless the request carries an explicit worker count. Every
/// source runs the very same [`transcode::run`] pipeline a single file would,
/// so a folder export publishes exactly the sidecars an individual export
/// would. Returns the per-source receipts, the per-source errors, and the
/// worker count the batch ran on.
fn run_batch(
    sources: &[PathBuf],
    planned_outputs: &[PathBuf],
    p: &Profile,
    req: &Request,
    mut progress: impl FnMut(f32, String) -> R<()>,
) -> R<(Vec<Value>, Vec<Value>, usize)> {
    let worker_count = resolve_batch_workers(req.workers, sources.len());
    let mut results = vec![];
    let mut errors = vec![];
    if worker_count <= 1 {
        for (i, (path, out)) in sources.iter().zip(planned_outputs.iter()).enumerate() {
            let label = path.file_name().unwrap().to_string_lossy();
            progress(i as f32 / sources.len() as f32, label.to_string())?;
            let mut cancel = None;
            let result = transcode::run(path, out, p, req, |f| {
                let r = progress((i as f32 + f) / sources.len() as f32, label.to_string());
                if let Err(e) = &r {
                    cancel = Some(e.clone());
                }
                r
            });
            if let Some(e) = cancel {
                return Err(e);
            }
            match result {
                Ok(v) => results.push(v),
                Err(e) => errors.push(json!({"source":path,"error":e})),
            }
        }
    } else {
        use std::sync::{
            atomic::{AtomicBool, AtomicUsize, Ordering},
            mpsc,
        };
        enum BatchMsg {
            Progress(usize, f32, String),
            Done(usize, Result<Value, String>),
        }
        let total = sources.len();
        let next_idx = AtomicUsize::new(0);
        let cancelled = AtomicBool::new(false);
        let mut slots: Vec<Option<Result<Value, String>>> = vec![None; total];
        let mut item_progress = vec![0.0f32; total];
        let mut cancel_err: Option<String> = None;

        std::thread::scope(|scope| -> R<()> {
            // Honor the exact worker count, including idle workers. Reserve
            // fallibly before starting any writes. Only workers with files
            // need a pending progress message.
            let mut workers = Vec::new();
            workers.try_reserve_exact(worker_count)
                .map_err(|e| format!("Could not allocate conversion workers: {e}"))?;
            let (tx, rx) = mpsc::sync_channel::<BatchMsg>(worker_count.min(total));
            for _ in 0..worker_count {
                let tx = tx.clone();
                let sources_ref = sources;
                let outputs_ref = &planned_outputs;
                let p_ref = p;
                let req_ref = req;
                let next_ref = &next_idx;
                let cancelled_ref = &cancelled;
                let worker = std::thread::Builder::new().spawn_scoped(scope, move || {
                    loop {
                        if cancelled_ref.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = next_ref.fetch_add(1, Ordering::AcqRel);
                        if idx >= sources_ref.len() {
                            break;
                        }
                        let path = &sources_ref[idx];
                        let out = &outputs_ref[idx];
                        let label = path
                            .file_name()
                            .map(|n| n.to_string_lossy().into_owned())
                            .unwrap_or_default();
                        let _ = tx.send(BatchMsg::Progress(idx, 0.0, label.clone()));
                        let res = transcode::run(path, out, p_ref, req_ref, |f| {
                            if cancelled_ref.load(Ordering::Acquire) {
                                return Err("cancelled".into());
                            }
                            let _ = tx.send(BatchMsg::Progress(
                                idx,
                                f.clamp(0.0, 1.0),
                                label.clone(),
                            ));
                            Ok(())
                        });
                        let _ = tx.send(BatchMsg::Done(idx, res));
                    }
                });
                match worker {
                    Ok(worker) => workers.push(worker),
                    Err(error) => {
                        cancelled.store(true, Ordering::Release);
                        cancel_err = Some(format!("Could not start conversion worker: {error}"));
                        break;
                    }
                }
            }
            drop(tx);

            for msg in rx {
                match msg {
                    BatchMsg::Progress(idx, frac, label) => {
                        item_progress[idx] = frac;
                        if cancel_err.is_none() {
                            let sum: f32 = item_progress.iter().sum();
                            let overall = (sum / total as f32).clamp(0.0, 1.0);
                            if let Err(e) = progress(overall, label) {
                                cancelled.store(true, Ordering::Release);
                                cancel_err = Some(e);
                            }
                        }
                    }
                    BatchMsg::Done(idx, res) => {
                        item_progress[idx] = 1.0;
                        slots[idx] = Some(res);
                    }
                }
            }
            for worker in workers {
                if worker.join().is_err() && cancel_err.is_none() {
                    cancel_err = Some("Conversion worker stopped unexpectedly".into());
                }
            }
            Ok(())
        })?;

        if let Some(e) = cancel_err {
            return Err(e);
        }
        for (path, slot) in sources.iter().zip(slots.into_iter()) {
            match slot.unwrap_or_else(|| Err("Batch worker exited unexpectedly".into())) {
                Ok(v) => results.push(v),
                Err(e) => errors.push(json!({"source":path,"error":e})),
            }
        }
    }
    Ok((results, errors, worker_count))
}

/// Build deterministic, collision-safe batch output paths inside `output_dir`.
///
/// `extension` is the file extension every planned path carries: the target
/// container for a batch conversion, or the planned extension of the marker
/// sidecar for a batch marker export. Inputs
/// whose stems are unique within the batch keep `<stem>.<extension>` so
/// existing output names remain unchanged and re-running into the same folder
/// refuses to overwrite existing files. When two or more batch inputs map to
/// the same case-insensitive stem (for example `clip.mp4` and `clip.mkv`, or
/// `clip.mp4` and `clip.wav`), each colliding input is deterministically
/// disambiguated with its sanitized lowercase source extension (`clip-mp4.mov`,
/// `clip-mkv.mov`). Secondary collisions (such as a sibling `clip-mp4.ts` or
/// case-only filename variants on case-sensitive filesystems) are resolved
/// deterministically so every source maps to a unique path.
pub(crate) fn batch_output_paths(
    sources: &[PathBuf],
    output_dir: &Path,
    extension: &str,
) -> Vec<PathBuf> {
    use sha2::{Digest, Sha256};
    use std::collections::{HashMap, HashSet};

    let fold_case = |s: &str| s.to_lowercase();

    let mut stems = Vec::with_capacity(sources.len());
    let mut exts = Vec::with_capacity(sources.len());
    for src in sources {
        let stem = src
            .file_stem()
            .and_then(|s| s.to_str())
            .filter(|s| !s.is_empty())
            .unwrap_or("converted")
            .to_owned();
        let ext_raw = src
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let ext: String = ext_raw
            .chars()
            .filter(|c| c.is_ascii_alphanumeric() || matches!(c, '-' | '_'))
            .collect();
        let ext = if ext.is_empty() {
            "src".to_owned()
        } else {
            ext
        };
        stems.push(stem);
        exts.push(ext);
    }

    let mut candidates = stems.clone();
    let mut has_ext_suffix = vec![false; sources.len()];

    loop {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for cand in &candidates {
            *counts.entry(fold_case(cand)).or_insert(0) += 1;
        }
        let mut changed = false;
        for i in 0..candidates.len() {
            if counts[&fold_case(&candidates[i])] > 1 && !has_ext_suffix[i] {
                candidates[i] = format!("{}-{}", stems[i], exts[i]);
                has_ext_suffix[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Resolve any remaining case-folded collision (for example `Clip.mp4` and
    // `clip.mp4`, Unicode `Éclair.mp4` and `éclair.mp4`, or secondary collisions
    // with pre-suffixed names) deterministically until every candidate is unique
    // under Unicode case folding.
    let mut has_hash_suffix = vec![false; sources.len()];
    loop {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for cand in &candidates {
            *counts.entry(fold_case(cand)).or_insert(0) += 1;
        }
        let mut changed = false;
        for i in 0..candidates.len() {
            if counts[&fold_case(&candidates[i])] > 1 && !has_hash_suffix[i] {
                let exact = sources[i].to_string_lossy();
                let digest = Sha256::digest(exact.as_bytes());
                let tag = format!("{:02x}{:02x}{:02x}", digest[0], digest[1], digest[2]);
                candidates[i] = format!("{}-{tag}", candidates[i]);
                has_hash_suffix[i] = true;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }

    // Final safety guarantee: if two entries still collide case-insensitively
    // (e.g., identical paths or a synthetic hash collision), append a monotonic
    // numeric suffix that never overlaps any existing candidate.
    let mut used: HashSet<String> = HashSet::with_capacity(candidates.len());
    for cand in &mut candidates {
        let folded = fold_case(cand);
        if used.contains(&folded) {
            let base = cand.clone();
            let mut n = 2usize;
            loop {
                let next = format!("{base}-{n}");
                let next_folded = fold_case(&next);
                if !used.contains(&next_folded) {
                    *cand = next;
                    used.insert(next_folded);
                    break;
                }
                n += 1;
            }
        } else {
            used.insert(folded);
        }
    }

    candidates
        .into_iter()
        .map(|stem| output_dir.join(format!("{stem}.{extension}")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validate_rejects_incompatible_overrides_and_persistent_commands() {
        for (id, _) in GOALS {
            load(id).unwrap().validate().unwrap();
        }
        for fields in [
            json!({"rate_control":"cqp"}),
            json!({"codec":"dnxhr_hq","container":"mp4"}),
            json!({"cfr":[0,1]}),
            json!({"cfr":[24,1],"drop_frame":true}),
            json!({"stems":[{"name":"Mic","track":0}]}),
            json!({"stems":[{"name":"Mic","track":1},{"name":"mic","track":2}]}),
            json!({"stems":[{"name":"Mic","track":1,"channels":[0]}]}),
            json!({"memory_budget":"yolo"}),
            json!({"drift_ppm":-1000000}),
        ] {
            let request = json!({"action":"validate","overrides":fields});
            assert!(operation(&request, |_, _| Ok(())).is_err(), "{fields}");
        }
        // Uncapped operational parameters are accepted when mathematically valid.
        for fields in [
            json!({"codec":"h264","container":"mp4","rate_control":"vbr_1pass","target_kbps":2_500_000,"max_kbps":4_000_000,"keyframe_interval":25000}),
            json!({"cfr":[240,1]}),
            json!({"cfr":[25000,1001]}),
            json!({"audio_offset_ms":7_200_000,"drift_ppm":250_000}),
            json!({"stems":[{"name":"Ambisonics","track":1,"channels":[1,2,3,4,5,6,7,8,9,10,11,12],"offset_ms":-7_200_000}]}),
            json!({"audio_codec":"pcm","audio_bit_depth":24,"audio_sample_rate":192000,"scene_threshold":30,"buffer_size_kbps":500000}),
        ] {
            let request = json!({"action":"validate","overrides":fields});
            assert!(operation(&request, |_, _| Ok(())).is_ok(), "{fields}");
        }
        assert!(profile_file("../escape").is_err());
        assert!(save("EDIT", &Profile::default()).is_err());
        assert!(validate_defaults(json!({"action":"apply"}).as_object().unwrap()).is_err());
        assert!(validate_defaults(json!({"profile":"edit"}).as_object().unwrap()).is_ok());
    }

    #[test]
    fn export_format_parses_the_published_names() {
        assert_eq!(ExportFormat::parse("xml").unwrap(), ExportFormat::Xml);
        assert_eq!(ExportFormat::parse(" XML ").unwrap(), ExportFormat::Xml);
        assert_eq!(ExportFormat::parse("Json").unwrap(), ExportFormat::Json);
        assert_eq!(ExportFormat::parse("csv").unwrap(), ExportFormat::Csv);
        assert_eq!(ExportFormat::parse("EDL").unwrap(), ExportFormat::Edl);
        assert_eq!(ExportFormat::Xml.published_name(), "xml");
        assert_eq!(ExportFormat::Json.published_name(), "ingest.json");
        assert_eq!(ExportFormat::Csv.published_name(), "csv");
        assert_eq!(ExportFormat::Edl.published_name(), "edl");
        assert_eq!(ExportFormat::Json.planned_extension(), "json");
        assert!(ExportFormat::Xml.uses_xml_units());
        assert!(!ExportFormat::Json.uses_xml_units());
        assert!(!ExportFormat::Csv.uses_xml_units());
        assert!(!ExportFormat::Edl.uses_xml_units());
        let fault = ExportFormat::parse("yaml").unwrap_err();
        assert!(fault.contains("use xml, json, csv or edl"), "{fault}");
        assert!(ExportFormat::parse("").is_err());
    }

    #[test]
    fn frame_rate_accepts_a_scalar_or_a_pair_and_refuses_zero() {
        let scalar: FrameRate = serde_json::from_str("25").unwrap();
        assert_eq!(scalar, FrameRate((25, 1)));
        let pair: FrameRate = serde_json::from_str("[30000, 1001]").unwrap();
        assert_eq!(pair, FrameRate((30000, 1001)));
        assert!(serde_json::from_str::<FrameRate>("0").is_err());
        assert!(serde_json::from_str::<FrameRate>("[30000, 0]").is_err());
        assert!(serde_json::from_str::<FrameRate>("[0, 1001]").is_err());
        // A rate that does not fit a 32-bit pair or carries extra items is refused, never truncated.
        assert!(serde_json::from_str::<FrameRate>("5000000000").is_err());
        assert!(serde_json::from_str::<FrameRate>("[5000000000, 1]").is_err());
        assert!(serde_json::from_str::<FrameRate>("[30000, 1001, 1]").is_err());
    }

    #[test]
    fn the_published_sidecar_name_is_derived_once() {
        use std::path::Path;
        // A planned batch output carries the last part of the published name,
        // so the published name is derived from it without doubling.
        for (format, planned, published) in [
            (ExportFormat::Xml, "movie.xml", "movie.xml"),
            (ExportFormat::Json, "movie.json", "movie.ingest.json"),
            (ExportFormat::Csv, "movie.csv", "movie.csv"),
            (ExportFormat::Edl, "movie.edl", "movie.edl"),
        ] {
            let planned = Path::new(planned);
            assert_eq!(
                format.sidecar_path(planned),
                Path::new(published),
                "{format:?}"
            );
            // An output that already carries the published name keeps it.
            assert_eq!(
                format.sidecar_path(Path::new(published)),
                Path::new(published),
                "{format:?}"
            );
        }
        // A stem ending with the format name still receives its extension.
        assert_eq!(
            ExportFormat::Csv.sidecar_path(Path::new("my_csv")),
            Path::new("my_csv.csv")
        );
        // The manifest keeps its long-standing name beside the media.
        assert_eq!(
            ExportFormat::manifest_path(Path::new("movie.mp4")),
            Path::new("movie.ingest.json")
        );
    }

    #[test]
    fn export_controls_are_validated_before_any_media_work() {
        let src = Path::new("nowhere/missing.mp4");
        let fault = operation(
            &json!({"action":"export","source":src,"export_format":"yaml"}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("use xml, json, csv or edl"), "{fault}");
        let fault = operation(
            &json!({"action":"export","source":src,"csv_delimiter":"||"}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("comma, semicolon, tab or pipe"), "{fault}");
        let fault = operation(
            &json!({"action":"export","source":src,"csv_delimiter":"\""}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("double quote"), "{fault}");
        let fault = operation(
            &json!({"action":"export","source":src,"overrides":{"sidecars":false}}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("sidecars=false"), "{fault}");
        let fault = operation(
            &json!({"action":"export","source":src,"sidecars":false}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("sidecars=false"), "{fault}");
        let fault = operation(
            &json!({"action":"export","source":src,"export_frame_rate":[25,0]}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("Conversion profiles"), "{fault}");
        // The export controls belong to apply and export, not to the list actions.
        let fault = operation(
            &json!({"action":"list","export_format":"csv"}),
            |_, _| Ok(()),
        )
        .unwrap_err();
        assert!(fault.contains("Unexpected conversion fields"), "{fault}");
    }

    #[test]
    fn cancel_during_second_pass_or_publication_removes_only_this_job() {
        use crate::media_pipeline::mpeg2::{generate_mpeg2_clip, Mpeg2ClipSpec, VideoAspect};
        let _lock = crate::overrides::test_env_lock();
        let data = crate::overrides::TestDataDir::new("conversion-cancel");
        let src = data.path.join("source.m2v");
        let out = data.path.join("send.mp4");
        let clip = generate_mpeg2_clip(&Mpeg2ClipSpec {
            width: 64,
            height: 48,
            aspect: VideoAspect::Ratio4x3,
            frame_count: 6,
            telecined: false,
            letterboxed: false,
            luma_level: 100,
        });
        fs::write(&src, &clip).unwrap();
        let args = json!({"action":"apply","source":src,"output":out,"profile":"share","overrides":{"sidecars":true}});
        for at in [0.6, 1.] {
            let err = operation(&args, |p, _| {
                if p >= at {
                    Err("cancelled".into())
                } else {
                    Ok(())
                }
            })
            .unwrap_err();
            assert_eq!(err, "cancelled");
            assert!(
                !out.exists()
                    && !out.with_extension("xml").exists()
                    && !out.with_extension("ingest.json").exists()
            );
            assert_eq!(fs::read(&src).unwrap(), clip);
        }
    }

    #[test]
    fn batch_output_paths_disambiguates_collisions_deterministically() {
        let out_dir = Path::new("edits");
        // Unique stems stay untouched so existing names and overwrite protection are preserved.
        let unique = vec![PathBuf::from("in/first.mp4"), PathBuf::from("in/second.mp4")];
        assert_eq!(
            batch_output_paths(&unique, out_dir, "mov"),
            vec![PathBuf::from("edits/first.mov"), PathBuf::from("edits/second.mov")]
        );

        // Same stem with different extensions disambiguates deterministically by extension,
        // including secondary collisions with an existing `<stem>-<ext>` file.
        let colliding = vec![
            PathBuf::from("in/clip-mp4.ts"),
            PathBuf::from("in/clip.mkv"),
            PathBuf::from("in/clip.mp4"),
            PathBuf::from("in/clip.wav"),
            PathBuf::from("in/unique.flac"),
        ];
        let planned = batch_output_paths(&colliding, out_dir, "mov");
        assert_eq!(
            planned,
            vec![
                PathBuf::from("edits/clip-mp4-ts.mov"),
                PathBuf::from("edits/clip-mkv.mov"),
                PathBuf::from("edits/clip-mp4.mov"),
                PathBuf::from("edits/clip-wav.mov"),
                PathBuf::from("edits/unique.mov"),
            ]
        );
        // Deterministic across repeated runs.
        assert_eq!(planned, batch_output_paths(&colliding, out_dir, "mov"));

        // Case-insensitive collisions (e.g. Windows/macOS) and case-only duplicates
        // both yield unique case-folded output names.
        let case_mixed = vec![
            PathBuf::from("in/Clip.mp4"),
            PathBuf::from("in/clip.mkv"),
            PathBuf::from("in/clip.mp4"),
        ];
        let case_out = batch_output_paths(&case_mixed, out_dir, "mov");
        let lowered: std::collections::HashSet<String> = case_out
            .iter()
            .map(|p| p.to_string_lossy().to_lowercase())
            .collect();
        assert_eq!(lowered.len(), 3, "{case_out:?}");
        assert_eq!(case_out, batch_output_paths(&case_mixed, out_dir, "mov"));

        // Unicode case-folding collisions (`Éclair` vs `éclair`, `Café` vs `CAFÉ`)
        // and same-filename paths from different directories must all disambiguate
        // cleanly without any case-folded collision.
        let unicode_cases = vec![
            PathBuf::from("in/Éclair.mp4"),
            PathBuf::from("in/éclair.mkv"),
            PathBuf::from("in/ÉCLAIR.mp4"),
            PathBuf::from("in/Café.wav"),
            PathBuf::from("in/café.flac"),
            PathBuf::from("dir_a/same.mp4"),
            PathBuf::from("dir_b/same.mp4"),
        ];
        let unicode_out = batch_output_paths(&unicode_cases, out_dir, "mov");
        let unicode_folded: std::collections::HashSet<String> = unicode_out
            .iter()
            .map(|p| p.to_string_lossy().to_lowercase())
            .collect();
        assert_eq!(unicode_folded.len(), unicode_cases.len(), "{unicode_out:?}");
        assert_eq!(
            unicode_out,
            batch_output_paths(&unicode_cases, out_dir, "mov")
        );
    }

    #[test]
    fn resolve_batch_workers_honors_runtime_settings_and_yolo_mode() {
        let _lock = crate::overrides::test_env_lock();
        let _budget_guard = crate::memory_budget::SharedBudgetTestGuard::lock();
        crate::overrides::clear_cli_overrides();
        std::env::remove_var("DISC_SEQUENTIAL");
        std::env::remove_var("DISC_PARALLEL_ENCODES");
        let data = crate::overrides::TestDataDir::new("batch-workers");

        // Explicit per-request worker count wins (even when some workers will be idle).
        assert_eq!(resolve_batch_workers(Some(5), 8), 5);
        assert_eq!(resolve_batch_workers(Some(5), 3), 5);
        assert_eq!(resolve_batch_workers(Some(2), 1), 2);

        // Standard mode default scales proportionally with host CPU cores.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"memory_budget.mode":"standard","compute.parallel_encodes":0}}"#,
        )
        .unwrap();
        let expected_std = crate::memory_budget::auto_parallel_encodes(
            crate::memory_budget::ResourceMode::Standard,
            crate::memory_budget::host_cpu_cores(),
        )
        .min(8);
        assert_eq!(resolve_batch_workers(None, 8), expected_std);

        // Runtime setting compute.parallel_encodes overrides the default.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"memory_budget.mode":"standard","compute.parallel_encodes":4}}"#,
        )
        .unwrap();
        assert_eq!(resolve_batch_workers(None, 8), 4);
        assert_eq!(resolve_batch_workers(None, 1), 4);
        std::env::set_var("DISC_PARALLEL_ENCODES", "7");
        assert_eq!(resolve_batch_workers(None, 2), 7);
        std::env::remove_var("DISC_PARALLEL_ENCODES");

        // YOLO mode lifts auto batch concurrency to host CPU cores.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"memory_budget.mode":"yolo","compute.parallel_encodes":0}}"#,
        )
        .unwrap();
        let expected_yolo = crate::memory_budget::host_cpu_cores().min(32).max(1);
        assert_eq!(resolve_batch_workers(None, 32), expected_yolo);

        // Sequential override forces 1 worker.
        std::env::set_var("DISC_SEQUENTIAL", "1");
        assert_eq!(resolve_batch_workers(None, 8), 1);
        std::env::remove_var("DISC_SEQUENTIAL");

        // Restore standard mode in shared config.
        fs::write(
            data.path.join("studio.json"),
            r#"{"overrides":{"memory_budget.mode":"standard","compute.parallel_encodes":0}}"#,
        )
        .unwrap();
        let _ = crate::engine_cli::sync_memory_budget_settings();
    }

    #[test]
    fn flat_override_hoisting_preserves_nested_precedence_and_skips_auto() {
        let mut req = json!({
            "action": "validate",
            "profile": "share",
            "codec": "auto",
            "container": "",
            "quantizer": 20,
            "target_kbps": 8000,
            "overrides": {
                "target_kbps": 12000
            }
        });
        hoist_flat_overrides(&mut req);
        assert!(req.get("codec").is_none());
        assert!(req.get("container").is_none());
        assert!(req.get("quantizer").is_none());
        assert!(req.get("target_kbps").is_none());
        let overrides = req["overrides"].as_object().expect("hoisted overrides");
        assert!(overrides.get("codec").is_none());
        assert!(overrides.get("container").is_none());
        assert_eq!(overrides["quantizer"], json!(20));
        // Nested override takes precedence over flat override for the same key.
        assert_eq!(overrides["target_kbps"], json!(12000));

        // End-to-end validate succeeds with flat "auto" choices and hoisted numeric overrides.
        let validated = operation(
            &json!({
                "action": "validate",
                "profile": "share",
                "codec": "auto",
                "quantizer": 20,
                "overrides": { "target_kbps": 12000 }
            }),
            |_, _| Ok(()),
        )
        .expect("validate with flat and nested overrides");
        assert_eq!(validated["profile"]["codec"], json!("h264"));
        assert_eq!(validated["profile"]["quantizer"], json!(20));
        assert_eq!(validated["profile"]["target_kbps"], json!(12000));
    }
}
