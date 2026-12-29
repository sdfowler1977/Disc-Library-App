//! Carrying the high dynamic range signalling of a movie into a new file.
//!
//! The operation reads the signalling a movie carries and writes a copy that
//! keeps it: the colour description, the mastering display colour volume,
//! the content light level, the Dolby Vision configuration records and the
//! dynamic metadata of the picture.
//!
//! What happens to the signalling is chosen at runtime. The `off` mode
//! leaves it out, the `preserve` mode carries it and the `strict` mode
//! refuses a source whose signalling the file cannot hold, so a file never
//! claims a light the picture does not have.
//!
//! Nothing else is written: no watermark, no location, no date and no name
//! of an encoder.

use serde_json::{json, Value};

use disc_library::hdr_metadata::{self, DolbyVisionConfiguration, Mode, Signalling};

/// The name the operation is known by.
pub const OPERATION: &str = "hdr_metadata";

/// The result of an operation that can fail.
type R<T> = Result<T, String>;

/// The text of a field, with a default when the field is not there.
fn field_text(input: &Value, key: &str, default: &str) -> String {
    match input.get(key) {
        Some(Value::String(value)) => value.clone(),
        Some(Value::Number(value)) => value.to_string(),
        _ => default.to_string(),
    }
}

/// Whether a field is a switch.
fn field_bool(input: &Value, key: &str, default: bool) -> R<bool> {
    match input.get(key) {
        Some(Value::Bool(flag)) => Ok(*flag),
        Some(Value::Number(value)) => Ok(value.as_i64().is_some_and(|number| number != 0)),
        Some(Value::String(text)) => match text.trim() {
            "true" | "1" | "yes" | "on" => Ok(true),
            "false" | "0" | "no" | "off" => Ok(false),
            _ => Err(format!("The {key} must be a switch")),
        },
        Some(Value::Null) | None => Ok(default),
        Some(_) => Err(format!("The {key} must be a switch")),
    }
}

/// The path of the source the operation works on.
fn source_path(request: &Value) -> R<std::path::PathBuf> {
    let mut text = field_text(request, "source", "");
    if text.trim().is_empty() {
        text = field_text(request, "source_path", "");
    }
    if text.trim().is_empty() {
        return Err(format!("{OPERATION}: provide a source"));
    }
    let path = std::path::PathBuf::from(text.trim());
    if !path.is_file() {
        return Err(format!(
            "{OPERATION}: the source does not exist: {}",
            path.display()
        ));
    }
    Ok(path)
}

/// The path of the file the operation writes.
fn output_path(request: &Value) -> R<std::path::PathBuf> {
    let text = field_text(request, "output", "");
    if text.trim().is_empty() {
        return Err(format!("{OPERATION}: provide an output"));
    }
    Ok(std::path::PathBuf::from(text.trim()))
}

/// The mode the operation runs in.
///
/// The request names the mode; when it does not, the mode the operator
/// configured in the settings is the one that runs.
fn effective_mode(request: &Value) -> R<Mode> {
    let named = field_text(request, "mode", "");
    if named.trim().is_empty() {
        return Ok(hdr_metadata::configured_mode());
    }
    Mode::parse(&named)
}

/// The video track of a source, with the signalling it carries.
fn video_track(path: &std::path::Path) -> R<disc_library::media_pipeline::mp4::Mp4Track> {
    let tracks = disc_library::media_pipeline::mp4::read_tracks(path)?;
    tracks
        .into_iter()
        .find(|track| track.is_video())
        .ok_or_else(|| format!("{OPERATION}: the source carries no video track"))
}

/// The signalling of a source, and the boxes the file can hold.
fn signalling_of(
    track: &disc_library::media_pipeline::mp4::Mp4Track,
) -> (Signalling, Vec<([u8; 4], Vec<u8>)>) {
    let signalling = Signalling::from_boxes(&track.hdr_boxes);
    let boxes = signalling.boxes(&track.codec);
    (signalling, boxes)
}

/// The names of the boxes that carry the signalling.
fn box_names(boxes: &[([u8; 4], Vec<u8>)]) -> Vec<String> {
    boxes
        .iter()
        .map(|(code, _)| String::from_utf8_lossy(code).into_owned())
        .collect()
}

/// Read what a movie carries and answer with it.
fn inspect(request: &Value) -> R<Value> {
    let source = source_path(request)?;
    let mode = effective_mode(request)?;
    let track = video_track(&source)?;
    let (signalling, boxes) = signalling_of(&track);
    let dynamic = hdr_metadata::dynamic_metadata_in_movie(&source)?;
    Ok(json!({
        "operation": OPERATION,
        "action": "inspect",
        "source": source.display().to_string(),
        "mode": mode.name(),
        "video_codec": track.codec,
        "high_dynamic_range": signalling.is_high_dynamic_range(),
        "signalling": signalling.to_json(),
        "boxes": box_names(&boxes),
        "dynamic_metadata": dynamic.as_ref().map(|metadata| json!({
            "bytes": metadata.payload.len(),
            "messages": metadata.messages,
        })),
    }))
}

/// Copy a movie into a new file that keeps the signalling of its picture.
fn preserve(request: &Value) -> R<Value> {
    let source = source_path(request)?;
    let output = output_path(request)?;
    let mode = effective_mode(request)?;
    let overwrite = field_bool(request, "overwrite", false)?;
    if output.exists() && !overwrite {
        return Err(format!(
            "{OPERATION}: the output already exists: {}",
            output.display()
        ));
    }
    let track = video_track(&source)?;
    let (signalling, boxes) = signalling_of(&track);

    // The strict mode refuses a source whose signalling the file cannot
    // hold, rather than writing a file that describes a light the picture
    // does not have.
    if mode == Mode::Strict && signalling.is_high_dynamic_range() {
        if signalling.dolby_vision.is_some()
            && !DolbyVisionConfiguration::supported_by(&track.codec)
        {
            return Err(format!(
                "{OPERATION}: the source carries Dolby Vision records that a {} track cannot hold",
                track.codec
            ));
        }
        if boxes.is_empty() {
            return Err(format!(
                "{OPERATION}: the source carries high dynamic range signalling that the file cannot hold"
            ));
        }
        if signalling.colour.is_none()
            && track
                .hdr_boxes
                .iter()
                .any(|(code, _)| code == b"colr")
        {
            return Err(format!(
                "{OPERATION}: the colour description of the source cannot be read"
            ));
        }
    }

    let dynamic_before = hdr_metadata::dynamic_metadata_in_movie(&source)?;
    let mut progress = |_fraction: f32| Ok(());
    let mut copy = crate::media_pipeline::EncodeRequest {
        source: &source,
        output: &output,
        height: 0,
        bitrate_kbps: 0,
        tags: disc_library::media_pipeline::MediaTags::default(),
        chapters: Vec::new(),
        cleanup: Default::default(),
        deinterlace: None,
        resampler: disc_library::media_pipeline::scale::Resampler::Lanczos,
        frame_rate: None,
        target: None,
        pad: None,
        detail: false,
        grain: None,
        audio_stream: None,
        audio_out: None,
        neural: None,
        reframe: None,
        progress: &mut progress,
    };
    let summary = crate::media_pipeline::remux_mp4(&mut copy, mode)?;

    // The signalling of the file that was written is read back, so the
    // report tells what the file holds and not only what the source held.
    let written = video_track(&output)?;
    let written_signalling = Signalling::from_boxes(&written.hdr_boxes);

    // The dynamic metadata travels in the pictures themselves, so the file
    // that was written is read back to see that it is still there.
    let dynamic_after = hdr_metadata::dynamic_metadata_in_movie(&output)?;
    let dynamic_preserved = match (&dynamic_before, &dynamic_after) {
        (Some(before), Some(after)) => before.payload == after.payload,
        (None, None) => true,
        _ => false,
    };
    if mode == Mode::Strict && !dynamic_preserved {
        // The file would claim a light the picture does not have, so it is
        // taken away again and the copy is refused.
        let _ = std::fs::remove_file(&output);
        return Err(format!(
            "{OPERATION}: the dynamic metadata of the source did not survive the copy"
        ));
    }

    Ok(json!({
        "operation": OPERATION,
        "action": "preserve",
        "source": source.display().to_string(),
        "output": output.display().to_string(),
        "mode": mode.name(),
        "summary": summary,
        "video_codec": track.codec,
        "high_dynamic_range": signalling.is_high_dynamic_range(),
        "signalling": signalling.to_json(),
        "boxes": box_names(&boxes),
        "carried": box_names(&written_signalling.boxes(&written.codec)),
        "dynamic_metadata": dynamic_before.as_ref().map(|metadata| json!({
            "bytes": metadata.payload.len(),
            "messages": metadata.messages,
            "preserved": dynamic_preserved,
        })),
    }))
}

/// The operation entry the command line, the served surface and the
/// operations panel all dispatch through.
pub fn operation(request: &Value) -> R<Value> {
    let action = field_text(request, "action", "inspect");
    match action.trim() {
        "inspect" => inspect(request),
        "preserve" => preserve(request),
        other => Err(format!(
            "{OPERATION}: unknown action '{other}' (expected inspect or preserve)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_operation_reads_the_mode_of_a_request() {
        let request = json!({"mode": "strict"});
        assert_eq!(effective_mode(&request).unwrap(), Mode::Strict);
        let request = json!({"mode": "OFF"});
        assert_eq!(effective_mode(&request).unwrap(), Mode::Off);
        let request = json!({"mode": "halfway"});
        assert!(effective_mode(&request).is_err());
    }

    #[test]
    fn the_operation_refuses_an_unknown_action() {
        let request = json!({"action": "invent"});
        assert!(operation(&request).is_err());
    }

    #[test]
    fn the_operation_refuses_a_source_that_is_not_there() {
        let request = json!({"source": "nowhere.mov"});
        assert!(operation(&request).is_err());
    }
}
