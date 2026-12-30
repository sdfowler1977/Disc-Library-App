//! The DTS core decoder operation: probe, decode and downmix a core stream.
//!
//! The decoder follows ETSI TS 102 114 and reads the Coherent Acoustics core
//! of a DTS stream.  The extension substreams of DTS-HD and of DTS-ES are not
//! part of the core, so a stream that carries one is decoded through its core
//! and the extension is reported rather than reconstructed.

use std::path::Path;

use serde_json::{json, Map, Value};

use crate::audio_mastering::{Soundtrack, WaveFormat};
use crate::media_pipeline::dts;

/// The result of an operation.
type R<T> = Result<T, String>;

/// The actions the operation understands.
pub const ACTIONS: [&str; 3] = ["status", "inspect", "decode"];

/// The fields the operation understands.
pub const ALLOWED_FIELDS: [&str; 6] = [
    "action",
    "channels",
    "mode",
    "output",
    "source",
    "workers",
];

/// How the operation treats the stream.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DtsMode {
    /// Decode the core stream into sound.
    Decode,
    /// Keep the original stream and report what it carries.
    Passthrough,
}

impl DtsMode {
    /// The mode a name stands for.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "decode" => Some(Self::Decode),
            "passthrough" => Some(Self::Passthrough),
            _ => None,
        }
    }

    /// The name of the mode.
    pub fn name(self) -> &'static str {
        match self {
            Self::Decode => "decode",
            Self::Passthrough => "passthrough",
        }
    }
}

/// The runtime configuration of the operation.
#[derive(Clone, Debug)]
pub struct DtsDecodeConfig {
    /// Whether the core stream is decoded or passed through.
    pub mode: DtsMode,
    /// The number of channels the decoded sound carries.  Zero keeps the
    /// arrangement of the stream.
    pub channels: usize,
    /// The number of workers that reconstruct the channels of the stream.
    /// Zero leaves the choice to the resource policy of the host.
    pub workers: usize,
}

impl Default for DtsDecodeConfig {
    fn default() -> Self {
        Self {
            mode: DtsMode::Decode,
            channels: 0,
            workers: 0,
        }
    }
}

/// Validates a `dts_decode` operation request before any media work starts.
pub fn validate_request(action: &str, fields: &Map<String, Value>) -> R<()> {
    if !ACTIONS.contains(&action) {
        return Err(format!(
            "unknown dts_decode action '{action}' (expected one of: {})",
            ACTIONS.join(", ")
        ));
    }
    for key in fields.keys() {
        if !ALLOWED_FIELDS.contains(&key.as_str()) {
            return Err(format!("unknown dts_decode field '{key}'"));
        }
    }
    if let Some(mode) = fields.get("mode").and_then(Value::as_str) {
        if DtsMode::from_name(mode).is_none() {
            return Err(format!(
                "invalid dts_decode mode '{mode}' (expected decode or passthrough)"
            ));
        }
    }
    if let Some(value) = fields.get("channels") {
        let channels = value.as_u64().ok_or_else(|| {
            "invalid dts_decode channels (expected a whole number from 0 to 8)".to_owned()
        })?;
        if channels > 8 {
            return Err(format!(
                "invalid dts_decode channels '{channels}' (expected 0 to 8)"
            ));
        }
    }
    if let Some(value) = fields.get("workers") {
        requested_worker_count(value)?;
    }
    match action {
        "status" => {}
        "inspect" => {
            require_path_field(fields, "source")?;
        }
        "decode" => {
            require_path_field(fields, "source")?;
        }
        _ => unreachable!("the action is checked above"),
    }
    Ok(())
}

/// A field that must name a path.
fn require_path_field<'a>(fields: &'a Map<String, Value>, key: &str) -> R<&'a str> {
    let value = fields
        .get(key)
        .and_then(Value::as_str)
        .map(str::trim)
        .unwrap_or_default();
    if value.is_empty() {
        return Err(format!("dts_decode needs a '{key}' path"));
    }
    Ok(value)
}

/// Convert an explicitly requested worker count without changing its value.
fn requested_worker_count(value: &Value) -> R<usize> {
    let workers = value
        .as_u64()
        .ok_or("dts_decode workers must be a non-negative whole number")?;
    usize::try_from(workers)
        .map_err(|_| "dts_decode workers do not fit the host worker index type".into())
}

/// The operation itself.
///
/// The `status` action reports what the decoder can do, the `inspect` action
/// reports what a stream carries, and the `decode` action writes the decoded
/// sound to a wave file.
pub fn operation(request: &Value, config: &DtsDecodeConfig) -> R<Value> {
    let fields = request
        .as_object()
        .ok_or("dts_decode request must be a JSON object")?;
    let action = fields
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("status");
    validate_request(action, fields)?;
    let mode = fields
        .get("mode")
        .and_then(Value::as_str)
        .and_then(DtsMode::from_name)
        .unwrap_or(config.mode);
    let channels = match fields.get("channels") {
        Some(value) => value
            .as_u64()
            .and_then(|value| usize::try_from(value).ok())
            .ok_or("dts_decode channels do not fit the host channel index type")?,
        None => config.channels,
    };
    let workers = match fields.get("workers") {
        Some(value) => requested_worker_count(value)?,
        None => config.workers,
    };
    match action {
        "status" => Ok(status()),
        "inspect" => {
            let source = Path::new(require_path_field(fields, "source")?);
            inspect(source)
        }
        "decode" => {
            let source = Path::new(require_path_field(fields, "source")?);
            let output = Path::new(require_path_field(fields, "output")?);
            decode(source, output, mode, channels, workers)
        }
        _ => unreachable!("the action is checked above"),
    }
}

/// What the decoder can do.
fn status() -> Value {
    json!({
        "action": "status",
        "codec": "dts",
        "specification": "ETSI TS 102 114 Coherent Acoustics core",
        "actions": ACTIONS,
        "modes": ["decode", "passthrough"],
        "decodes": "The Coherent Acoustics core of a DTS stream",
        "does_not_decode": "The extension substreams of DTS-HD and of DTS-ES",
        "checksum": "The optional checksum of the core is extracted but never tested, as the specification demands",
        "extension_checksum": "The checksum of the header of an extension substream is verified",
        "note": "A stream that carries an extension is decoded through its core, and the extension is reported",
    })
}

/// What a stream carries.
fn inspect(source: &Path) -> R<Value> {
    let data = std::fs::read(source)
        .map_err(|error| format!("The source cannot be read: {error}"))?;
    let info = dts::inspect_stream(&data)?;
    let speakers = dts::speakers(info.amode, info.has_lfe);
    Ok(json!({
        "action": "inspect",
        "source": source.display().to_string(),
        "bytes": data.len(),
        "frames": info.frames,
        "sample_rate": info.sample_rate,
        "channels": speakers.len(),
        "primary_channels": info.channels,
        "speakers": speakers,
        "arrangement": info.amode,
        "has_lfe": info.has_lfe,
        "blocks": info.blocks,
        "extension": info.extension.name(),
        "extension_substream": info.has_extension_substream,
        "extension_bytes": info.extension_bytes,
        "extension_crc": info.extension_header.map(|header| header.crc_ok),
        "core_crc": info.core_crc,
        "truncated_bytes": info.truncated_bytes,
        "duration_seconds": duration_seconds(&info),
        "note": extension_note(&info),
    }))
}

/// The length of the stream in seconds.
fn duration_seconds(info: &dts::DtsStreamInfo) -> f64 {
    if info.sample_rate == 0 {
        return 0.0;
    }
    let samples = info.frames as f64 * info.blocks as f64 * 32.0;
    samples / f64::from(info.sample_rate)
}

/// The note that tells what the decoder did with the extension.
fn extension_note(info: &dts::DtsStreamInfo) -> String {
    let Some(header) = info.extension_header else {
        return if info.has_extension_substream {
            format!(
                "The stream carries a {} extension of {} bytes; the core was decoded and the extension was not",
                info.extension.name(),
                info.extension_bytes
            )
        } else {
            "The stream carries no extension".to_owned()
        };
    };
    let checksum = if header.crc_ok {
        "matches"
    } else {
        "does not match"
    };
    format!(
        "The stream carries an extension substream of {} bytes whose checksum {checksum}; the core was decoded and the extension was not",
        info.extension_bytes
    )
}

/// Decode a core stream into a wave file.
fn decode(
    source: &Path,
    output: &Path,
    mode: DtsMode,
    channels: usize,
    workers: usize,
) -> R<Value> {
    let data = std::fs::read(source)
        .map_err(|error| format!("The source cannot be read: {error}"))?;
    let info = dts::inspect_stream(&data)?;
    if mode == DtsMode::Passthrough {
        return Ok(json!({
            "action": "decode",
            "source": source.display().to_string(),
            "mode": mode.name(),
            "frames": info.frames,
            "bytes": data.len(),
            "sample_rate": info.sample_rate,
            "channels": info.channels + usize::from(info.has_lfe),
            "speakers": dts::speakers(info.amode, info.has_lfe),
            "has_lfe": info.has_lfe,
            "extension": info.extension.name(),
            "note": "The stream was passed through unchanged",
        }));
    }
    let pcm = dts::decode_pcm_with_workers(&data, workers)?;
    let source_speakers = pcm.wave_speakers();
    let pcm = pcm.into_wave();
    let planes = dts::downmix(&pcm.planes, &source_speakers, channels)?;
    let speakers = output_speakers(&source_speakers, channels, planes.len());
    let frames = planes.first().map_or(0, Vec::len);
    let mut samples = Vec::with_capacity(frames * planes.len());
    for index in 0..frames {
        for plane in &planes {
            samples.push(f32::from(plane[index]) / 32768.0);
        }
    }
    let mut track = Soundtrack::new(pcm.sample_rate, planes.len(), samples);
    track.channel_mask = Some(u32::from(mask_for(&speakers, planes.len())));
    crate::audio_mastering::write_wave(output, &track, WaveFormat::Pcm16)?;
    let peak = planes
        .iter()
        .flat_map(|plane| plane.iter())
        .map(|sample| i32::from(*sample).abs())
        .max()
        .unwrap_or(0);
    Ok(json!({
        "action": "decode",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "mode": mode.name(),
        "frames": info.frames,
        "sample_rate": pcm.sample_rate,
        "channels": planes.len(),
        "has_lfe": info.has_lfe,
        "speakers": speakers,
        "samples": frames,
        "duration_seconds": if pcm.sample_rate == 0 {
            0.0
        } else {
            frames as f64 / f64::from(pcm.sample_rate)
        },
        "peak": peak,
        "extension": info.extension.name(),
        "extension_crc": info.extension_header.map(|header| header.crc_ok),
        "core_crc": info.core_crc,
        "truncated_bytes": info.truncated_bytes,
        "workers_requested": workers,
        "workers": dts::resolve_workers(workers, info.channels),
        "note": extension_note(&info),
    }))
}

/// The speaker names of the output planes.
fn output_speakers(
    source: &[&'static str],
    requested: usize,
    output_channels: usize,
) -> Vec<&'static str> {
    if requested == 0 || requested == source.len() {
        return source.to_vec();
    }
    match output_channels {
        1 => vec!["C"],
        2 => vec!["L", "R"],
        6 => vec!["L", "R", "C", "Lfe", "Ls", "Rs"],
        _ => source.to_vec(),
    }
}

/// The WAVE channel mask of an output speaker layout.
///
/// A custom DTS arrangement does not become the standard 5.1 layout just
/// because it also has six channels. Return zero when a speaker has no
/// standard WAVE mask bit or when two speaker names would collide on a bit.
fn mask_for(speakers: &[&str], channels: usize) -> u16 {
    if speakers.len() != channels {
        return 0;
    }
    let mut mask = 0u16;
    for speaker in speakers {
        let bit = match *speaker {
            "L" => 0x0001,
            "R" => 0x0002,
            "C" => 0x0004,
            "Lfe" => 0x0008,
            "Ls" => 0x0010,
            "Rs" => 0x0020,
            "S" => 0x0100,
            _ => return 0,
        };
        if mask & bit != 0 {
            return 0;
        }
        mask |= bit;
    }
    mask
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_actions_and_fields_are_named() {
        assert_eq!(ACTIONS, ["status", "inspect", "decode"]);
        assert!(ALLOWED_FIELDS.contains(&"source"));
        assert!(ALLOWED_FIELDS.contains(&"output"));
    }

    #[test]
    fn an_unknown_action_is_refused() {
        let fields = Map::new();
        assert!(validate_request("render", &fields).is_err());
    }

    #[test]
    fn an_unknown_field_is_refused() {
        let mut fields = Map::new();
        fields.insert("bitrate".to_owned(), json!(640));
        assert!(validate_request("inspect", &fields).is_err());
    }

    #[test]
    fn a_decode_without_a_source_is_refused() {
        let fields = Map::new();
        assert!(validate_request("decode", &fields).is_err());
    }

    #[test]
    fn a_passthrough_mode_is_named() {
        assert_eq!(DtsMode::from_name("passthrough"), Some(DtsMode::Passthrough));
        assert_eq!(DtsMode::from_name("decode"), Some(DtsMode::Decode));
        assert_eq!(DtsMode::from_name("copy"), None);
    }

    #[test]
    fn a_stereo_stream_mixes_down_to_mono() {
        let planes = vec![vec![1000, -1000], vec![-1000, 1000]];
        let mixed = dts::downmix(&planes, &["L", "R"], 1).expect("the mix");
        assert_eq!(mixed.len(), 1);
        assert_eq!(mixed[0], vec![0, 0]);
    }

    #[test]
    fn a_three_channel_stream_keeps_center_in_both_stereo_outputs() {
        let planes = vec![vec![1000, 1000], vec![0, 0], vec![0, 0]];
        let mixed = dts::downmix(&planes, &["C", "L", "R"], 2).expect("the mix");
        assert_eq!(mixed[0], vec![707, 707]);
        assert_eq!(mixed[1], vec![707, 707]);
    }

    #[test]
    fn a_custom_six_channel_layout_has_no_standard_wave_mask() {
        let speakers = ["L", "R", "Ls", "Rs", "Cl", "Cr"];
        assert_eq!(mask_for(&speakers, 6), 0);
        assert_eq!(
            mask_for(&["L", "R", "C", "Lfe", "Ls", "Rs"], 6),
            0x003f
        );
    }

    #[test]
    fn output_speaker_names_follow_the_downmix() {
        assert_eq!(
            output_speakers(&["L", "R", "C", "Lfe", "Ls", "Rs"], 2, 2),
            vec!["L", "R"]
        );
        assert_eq!(
            output_speakers(&["L", "R", "Ls", "Rs", "Cl", "Cr"], 0, 6),
            vec!["L", "R", "Ls", "Rs", "Cl", "Cr"]
        );
    }

    #[test]
    fn a_surround_stream_mixes_down_to_stereo() {
        let planes = vec![
            vec![1000, 0],
            vec![0, 1000],
            vec![0, 0],
            vec![500, 500],
        ];
        let speakers = ["L", "R", "Ls", "Lfe"];
        let mixed = dts::downmix(&planes, &speakers, 2).expect("the mix");
        assert_eq!(mixed.len(), 2);
        assert_eq!(mixed[0][0], 1000);
        assert_eq!(mixed[1][1], 1000);
    }

    #[test]
    fn a_request_of_zero_keeps_the_arrangement() {
        let planes = vec![vec![1, 2], vec![3, 4]];
        let mixed = dts::downmix(&planes, &["L", "R"], 0).expect("the mix");
        assert_eq!(mixed, planes);
    }
}
