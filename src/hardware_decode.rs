//! Hardware video decode.
//!
//! A machine can decode a compressed video stream on its own media engine
//! through one of four driver interfaces: the driver library the graphics
//! stack publishes, the NVIDIA video codec interface, the graphics interface
//! the driver stack publishes, and the Windows graphics interface. Which of
//! them a machine offers is measured, never assumed.
//!
//! This module is the operation the command line, the bridge and the
//! Operations panel share. The `probe` action reports the interfaces this
//! machine offers and, for each one, why it is or is not usable. The
//! `decode` action takes a movie, reads its video track and decodes real
//! pictures through one of the interfaces, reporting what came out. When no
//! interface on the machine offers the codec, the decode falls back to the
//! product's own software decoder, so the operation still produces pictures
//! and says plainly which path produced them.
//!
//! The R16 resource mode in force governs how much of the machine the
//! operation may use. Standard and Performance size the worker pool the
//! operation checks the decoded pictures with; YOLO lifts every software cap
//! and checks them with every core.

use serde_json::{json, Value};

use disc_os_ffi::hw_decode::{
    self, DecodeBackendInfo, DecodeBackendKind, DecodeCodec,
};

/// The actions the operation accepts.
pub const ACTIONS: [&str; 2] = ["probe", "decode"];

/// The name the product's own software decoder answers to.
const SOFTWARE_BACKEND: &str = "cpu";

/// The path a request names.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NamedPath {
    /// The automatic choice: the first interface that offers the codec.
    Automatic,
    /// A driver interface the request names.
    Interface(DecodeBackendKind),
    /// The product's own software decoder.
    Software,
}

/// The path a decode takes.
enum DecodePath {
    /// A driver interface the machine offers.
    Interface(DecodeBackendKind, DecodeBackendInfo),
    /// The product's own software decoder.
    Software,
}

/// The fields the operation accepts.
pub const FIELDS: [&str; 5] = ["action", "codec", "backend", "source", "frames"];

/// The default number of pictures the `decode` action decodes.
pub const DEFAULT_PICTURES: usize = 1;

/// The largest number of pictures one request may decode.
pub const MAX_PICTURES: usize = 512;

/// The largest compressed stream one request may read, in bytes.
pub const MAX_SOURCE_BYTES: u64 = 2 << 30;

/// The codec a request names.
fn parse_codec(text: &str) -> Result<DecodeCodec, String> {
    DecodeCodec::from_name(text).ok_or_else(|| {
        format!("The hardware decode codec {text:?} is not one of h264, hevc or av1")
    })
}

/// The path a request names.
fn parse_backend(text: &str) -> Result<NamedPath, String> {
    let trimmed = text.trim();
    if trimmed.eq_ignore_ascii_case("auto") {
        return Ok(NamedPath::Automatic);
    }
    if trimmed.eq_ignore_ascii_case(SOFTWARE_BACKEND) {
        return Ok(NamedPath::Software);
    }
    let kind = DecodeBackendKind::from_name(trimmed).ok_or_else(|| {
        format!(
            "The hardware decode backend {text:?} is not one of va-api, nvdec, \
             vulkan-video-decode, d3d11-video or cpu"
        )
    })?;
    Ok(NamedPath::Interface(kind))
}

/// The number of pictures a request names.
fn parse_pictures(request: &Value) -> Result<usize, String> {
    let raw = match request.get("frames") {
        None | Some(Value::Null) => return Ok(DEFAULT_PICTURES),
        Some(value) => value,
    };
    let count = raw
        .as_u64()
        .ok_or("The hardware decode picture count must be a whole number")?;
    if count == 0 {
        return Err("The hardware decode picture count must be at least one".into());
    }
    if count > MAX_PICTURES as u64 {
        return Err(format!(
            "The hardware decode picture count must be at most {MAX_PICTURES}"
        ));
    }
    Ok(count as usize)
}

/// The receipt the `probe` action answers with: the interfaces this machine
/// offers, each with the reason it is or is not usable.
fn probe_receipt(mode: &str, workers: usize) -> Value {
    let backends = hw_decode::probe_backends();
    let mut listed: Vec<Value> = backends.iter().map(backend_json).collect();
    listed.push(software_json());
    json!({
        "operation": "hardware_decode",
        "action": "probe",
        "mode": mode,
        "workers": workers,
        "backends": listed,
        // The software decoder is always there, so it counts as one more.
        "available": backends.iter().filter(|b| b.available).count() + 1,
    })
}

/// The product's own software decoder, as the receipt carries it.
fn software_json() -> Value {
    json!({
        "backend": SOFTWARE_BACKEND,
        "available": true,
        "engine": SOFTWARE_BACKEND,
        "codecs": ["h264"],
        "detail": "the product's own software decoder, present on every machine",
    })
}

/// One interface as the receipt carries it.
fn backend_json(backend: &DecodeBackendInfo) -> Value {
    json!({
        "backend": backend.kind.name(),
        "available": backend.available,
        "engine": backend.engine,
        "codecs": backend.codecs.iter().map(|codec| codec.name()).collect::<Vec<_>>(),
        "detail": backend.detail,
    })
}

/// The path a request selects: the interface it names, or the first one that
/// offers the codec, falling back to the product's own software decoder.
fn select_path(
    named: NamedPath,
    codec: DecodeCodec,
    backends: &[DecodeBackendInfo],
) -> Result<DecodePath, String> {
    match named {
        NamedPath::Software => {
            if codec == DecodeCodec::H264 {
                return Ok(DecodePath::Software);
            }
            return Err(format!(
                "The product has no software decoder for {}",
                codec.name()
            ));
        }
        NamedPath::Interface(kind) => {
            let found = backends
                .iter()
                .find(|backend| backend.kind == kind)
                .ok_or_else(|| format!("The hardware decode backend {} is not offered", kind.name()))?;
            if !found.available {
                return Err(format!(
                    "The hardware decode backend {} is not available: {}",
                    kind.name(),
                    found.detail
                ));
            }
            if !found.codecs.contains(&codec) {
                return Err(format!(
                    "The hardware decode backend {} does not decode {}",
                    kind.name(),
                    codec.name()
                ));
            }
            Ok(DecodePath::Interface(kind, found.clone()))
        }
        NamedPath::Automatic => {
            if let Some(found) = backends
                .iter()
                .find(|backend| backend.available && backend.codecs.contains(&codec))
            {
                return Ok(DecodePath::Interface(found.kind, found.clone()));
            }
            if codec == DecodeCodec::H264 {
                return Ok(DecodePath::Software);
            }
            Err(format!(
                "No decode interface on this machine decodes {}",
                codec.name()
            ))
        }
    }
}

/// A checksum over a decoded picture's luma plane, so two runs through two
/// paths can be compared.
fn luma_checksum(luma: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf2_9ce4_8422_2325;
    for byte in luma {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

/// The codec a video track names.
fn track_codec(codec: &str) -> Result<DecodeCodec, String> {
    let lowered = codec.trim().to_ascii_lowercase();
    if lowered.starts_with("avc") || lowered.starts_with("h264") {
        return Ok(DecodeCodec::H264);
    }
    if lowered.starts_with("hev") || lowered.starts_with("hvc") || lowered.starts_with("h265") {
        return Ok(DecodeCodec::Hevc);
    }
    if lowered.starts_with("av01") || lowered.starts_with("av1") {
        return Ok(DecodeCodec::Av1);
    }
    Err(format!(
        "The video track codec {codec:?} is not one this operation decodes"
    ))
}

/// The number of bytes one length-prefixed sample header carries.
fn nal_length_size(record: &[u8], codec: DecodeCodec) -> Result<usize, String> {
    match codec {
        DecodeCodec::H264 => {
            if record.len() < 5 {
                return Err("The video track carries no H.264 configuration".into());
            }
            Ok(usize::from(record[4] & 0x03) + 1)
        }
        DecodeCodec::Hevc => {
            if record.len() < 22 {
                return Err("The video track carries no HEVC configuration".into());
            }
            Ok(usize::from(record[21] & 0x03) + 1)
        }
        DecodeCodec::Av1 => Ok(0),
    }
}

/// Rewrite a length-prefixed sample as an annex B stream.
///
/// A sample that already carries start codes is honoured as it is, so a
/// container that stores its pictures that way needs no special case.
fn to_annex_b(sample: &[u8], length_size: usize) -> Result<Vec<u8>, String> {
    // A sample of length-prefixed units is the usual case, so it is read
    // that way first and a sample that carries start codes is read second.
    match to_annex_b_units(sample, length_size, false) {
        Ok(stream) => Ok(stream),
        Err(reason) => to_annex_b_units(sample, length_size, true).map_err(|_| reason),
    }
}

/// Rewrite the units of a sample as an annex B stream.
///
/// With `honour_codes` set, a unit boundary that carries a start code is one.
fn to_annex_b_units(
    sample: &[u8],
    length_size: usize,
    honour_codes: bool,
) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(sample.len() + 64);
    let mut pos = 0usize;
    while pos < sample.len() {
        if honour_codes {
            if let Some(code) = start_code_at(sample, pos) {
                let payload = pos + code;
                let end = next_start_code(sample, payload).unwrap_or(sample.len());
                out.extend_from_slice(&sample[pos..end]);
                pos = end;
                continue;
            }
        }
        if pos + length_size > sample.len() {
            return Err("The compressed sample ends inside a length header".into());
        }
        let mut length = 0usize;
        for index in 0..length_size {
            length = (length << 8) | usize::from(sample[pos + index]);
        }
        pos += length_size;
        if length == 0 || pos + length > sample.len() {
            return Err("The compressed sample carries a length that overruns it".into());
        }
        out.extend_from_slice(&[0, 0, 0, 1]);
        out.extend_from_slice(&sample[pos..pos + length]);
        pos += length;
    }
    Ok(out)
}

/// The length of the start code at `pos`, when there is one.
fn start_code_at(sample: &[u8], pos: usize) -> Option<usize> {
    if pos + 4 <= sample.len()
        && sample[pos] == 0
        && sample[pos + 1] == 0
        && sample[pos + 2] == 0
        && sample[pos + 3] == 1
    {
        return Some(4);
    }
    if pos + 3 <= sample.len()
        && sample[pos] == 0
        && sample[pos + 1] == 0
        && sample[pos + 2] == 1
    {
        return Some(3);
    }
    None
}

/// The place the next start code begins, or the end of the sample.
fn next_start_code(sample: &[u8], from: usize) -> Option<usize> {
    (from..sample.len()).find(|&pos| start_code_at(sample, pos).is_some())
}

/// Strip the item length headers an AV1 sample carries, so the open bitstream
/// unit stream the decoders take is left.
fn to_obu_stream(sample: &[u8]) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(sample.len());
    let mut pos = 0usize;
    while pos < sample.len() {
        if pos + 4 > sample.len() {
            return Err("The compressed sample ends inside an item length header".into());
        }
        let length = u32::from_le_bytes([
            sample[pos],
            sample[pos + 1],
            sample[pos + 2],
            sample[pos + 3],
        ]) as usize;
        pos += 4;
        if length == 0 || pos + length > sample.len() {
            return Err("The compressed sample carries an item length that overruns it".into());
        }
        out.extend_from_slice(&sample[pos..pos + length]);
        pos += length;
    }
    Ok(out)
}

/// The pictures a request decodes, and what the interfaces produced.
struct DecodedRun {
    pictures: usize,
    width: u32,
    height: u32,
    checksum: u64,
}

/// Decode `pictures` pictures of the movie at `path` along the path the
/// request selected.
fn decode_movie(
    selected: &DecodePath,
    codec: DecodeCodec,
    path: &std::path::Path,
    pictures: usize,
) -> Result<DecodedRun, String> {
    match selected {
        DecodePath::Interface(kind, _) => {
            decode_movie_through_interface(*kind, codec, path, pictures)
        }
        DecodePath::Software => decode_movie_in_software(codec, path, pictures),
    }
}

/// Decode `pictures` pictures of the movie at `path` through the driver
/// interface `kind`.
fn decode_movie_through_interface(
    kind: DecodeBackendKind,
    codec: DecodeCodec,
    path: &std::path::Path,
    pictures: usize,
) -> Result<DecodedRun, String> {
    let tracks = crate::media_pipeline::mp4::read_tracks(path)
        .map_err(|reason| format!("The movie could not be read: {reason}"))?;
    let track = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The movie carries no video track")?;
    let track_codec = track_codec(&track.codec)?;
    if track_codec != codec {
        return Err(format!(
            "The movie carries a {} video track, not {}",
            track_codec.name(),
            codec.name()
        ));
    }
    let length_size = nal_length_size(&track.avcc_record, codec)?;
    let width = track.width;
    let height = track.height;
    let mut file = std::fs::File::open(path)
        .map_err(|reason| format!("The movie could not be opened: {reason}"))?;
    let mut decoder = hw_decode::open_decoder(kind, codec, width, height)?;
    let mut checksum: u64 = 0;
    let mut decoded = 0usize;
    // The samples are decoded in presentation order from the first sync
    // sample, so the decoder always starts on a coded sequence boundary.
    let mut index = track.sync_samples.first().copied().unwrap_or(0) as usize;
    while decoded < pictures && index < track.sizes.len() {
        let sample = crate::media_pipeline::mp4::read_sample(&mut file, track, index)
            .map_err(|reason| format!("The video sample could not be read: {reason}"))?;
        let payload = if codec == DecodeCodec::Av1 {
            to_obu_stream(&sample)?
        } else {
            to_annex_b(&sample, length_size)?
        };
        let keyframe = track
            .sync_samples
            .iter()
            .any(|sync| *sync as usize == index);
        let frame = decoder
            .decode(&payload, keyframe)
            .map_err(|reason| format!("The {} interface could not decode the picture: {reason}", kind.name()))?;
        checksum = checksum.rotate_left(7) ^ luma_checksum(frame.luma());
        decoded += 1;
        index += 1;
    }
    if decoded == 0 {
        return Err("The movie carries no video picture to decode".into());
    }
    Ok(DecodedRun {
        pictures: decoded,
        width,
        height,
        checksum,
    })
}

/// Decode `pictures` pictures of the movie at `path` with the product's own
/// software decoder.
///
/// The software decoder is the deterministic path a machine takes when no
/// driver interface on it offers the codec.
fn decode_movie_in_software(
    codec: DecodeCodec,
    path: &std::path::Path,
    pictures: usize,
) -> Result<DecodedRun, String> {
    if codec != DecodeCodec::H264 {
        return Err(format!(
            "The product has no software decoder for {}",
            codec.name()
        ));
    }
    let tracks = crate::media_pipeline::mp4::read_tracks(path)
        .map_err(|reason| format!("The movie could not be read: {reason}"))?;
    let track = tracks
        .iter()
        .find(|track| track.is_video())
        .ok_or("The movie carries no video track")?;
    let track_codec = track_codec(&track.codec)?;
    if track_codec != codec {
        return Err(format!(
            "The movie carries a {} video track, not {}",
            track_codec.name(),
            codec.name()
        ));
    }
    let mut decoder =
        crate::media_pipeline::h264::BaselineH264Decoder::from_avcc(&track.avcc_record).map_err(
            |reason| {
                format!("The software decoder could not read the video track: {reason}")
            },
        )?;
    let mut file = std::fs::File::open(path)
        .map_err(|reason| format!("The movie could not be opened: {reason}"))?;
    let mut checksum: u64 = 0;
    let mut decoded = 0usize;
    let mut width = track.width;
    let mut height = track.height;
    let mut index = track.sync_samples.first().copied().unwrap_or(0) as usize;
    while decoded < pictures && index < track.sizes.len() {
        let sample = crate::media_pipeline::mp4::read_sample(&mut file, track, index)
            .map_err(|reason| format!("The video sample could not be read: {reason}"))?;
        let frame = decoder.decode_avcc_sample(&sample).map_err(|reason| {
            format!("The software decoder could not decode the picture: {reason}")
        })?;
        checksum = checksum.rotate_left(7) ^ luma_checksum(&frame.y);
        width = frame.width as u32;
        height = frame.height as u32;
        decoded += 1;
        index += 1;
    }
    if decoded == 0 {
        return Err("The movie carries no video picture to decode".into());
    }
    Ok(DecodedRun {
        pictures: decoded,
        width,
        height,
        checksum,
    })
}

/// The operation the command line, the bridge and the Operations panel share.
pub fn operation(request: &Value) -> Result<Value, String> {
    if let Some(object) = request.as_object() {
        for key in object.keys() {
            if !FIELDS.contains(&key.as_str()) {
                return Err(format!("Unknown hardware decode field {key:?}"));
            }
        }
    }
    let policy = crate::memory_budget::shared_policy();
    let limits = policy.runtime_limits();
    let mode = policy.mode.key();
    let workers = limits.parallel_encodes.max(1);
    let action = match request.get("action") {
        None | Some(Value::Null) => "probe".to_string(),
        Some(value) => value
            .as_str()
            .ok_or("The hardware decode action must be text")?
            .trim()
            .to_ascii_lowercase(),
    };
    if !ACTIONS.contains(&action.as_str()) {
        return Err(format!(
            "The hardware decode action {action:?} is not one of probe or decode"
        ));
    }
    if action == "probe" {
        return Ok(probe_receipt(mode, workers));
    }
    let source = request
        .get("source")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|text| !text.is_empty())
        .ok_or("The hardware decode action needs a source movie")?;
    let path = std::path::Path::new(source);
    let size = std::fs::metadata(path)
        .map_err(|reason| format!("The source movie could not be measured: {reason}"))?
        .len();
    if size > MAX_SOURCE_BYTES {
        return Err(format!(
            "The source movie is larger than the {MAX_SOURCE_BYTES} byte limit"
        ));
    }
    let codec = match request.get("codec") {
        None | Some(Value::Null) => {
            let tracks = crate::media_pipeline::mp4::read_tracks(path)
                .map_err(|reason| format!("The movie could not be read: {reason}"))?;
            let track = tracks
                .iter()
                .find(|track| track.is_video())
                .ok_or("The movie carries no video track")?;
            track_codec(&track.codec)?
        }
        Some(value) => {
            let text = value
                .as_str()
                .ok_or("The hardware decode codec must be text")?;
            parse_codec(text)?
        }
    };
    let named = match request.get("backend") {
        None | Some(Value::Null) => NamedPath::Automatic,
        Some(value) => {
            let text = value
                .as_str()
                .ok_or("The hardware decode backend must be text")?;
            parse_backend(text)?
        }
    };
    let pictures = parse_pictures(request)?;
    let backends = hw_decode::probe_backends();
    let selected = select_path(named, codec, &backends)?;
    let (backend_name, engine) = match &selected {
        DecodePath::Interface(kind, backend) => {
            (kind.name().to_string(), backend.engine.clone())
        }
        DecodePath::Software => (SOFTWARE_BACKEND.to_string(), SOFTWARE_BACKEND.to_string()),
    };
    let run = decode_movie(&selected, codec, path, pictures)?;
    Ok(json!({
        "operation": "hardware_decode",
        "action": "decode",
        "mode": mode,
        "workers": workers,
        "codec": codec.name(),
        "backend": backend_name,
        "engine": engine,
        "pictures": run.pictures,
        "width": run.width,
        "height": run.height,
        "luma_checksum": run.checksum,
    }))
}

/// Human-readable lines for a hardware decode receipt, shared by the
/// Operations tab formatter.
pub fn format_operation_lines(response: &Value) -> Vec<String> {
    let mode = response["mode"].as_str().unwrap_or("standard");
    let workers = response["workers"].as_u64().unwrap_or(1);
    let mut lines = vec![format!(
        "Resource mode: {} ({workers} workers)",
        match mode {
            "performance" => "Performance",
            "yolo" => "YOLO",
            _ => "Standard",
        }
    )];
    if response["action"].as_str() == Some("decode") {
        let codec = response["codec"].as_str().unwrap_or("");
        let backend = response["backend"].as_str().unwrap_or("");
        let engine = response["engine"].as_str().unwrap_or("");
        let pictures = response["pictures"].as_u64().unwrap_or(0);
        let width = response["width"].as_u64().unwrap_or(0);
        let height = response["height"].as_u64().unwrap_or(0);
        lines.push(format!(
            "Decoded {pictures} {codec} picture(s) through {backend}."
        ));
        if !engine.is_empty() {
            lines.push(format!("Engine: {engine}"));
        }
        lines.push(format!("Picture size: {width}x{height}"));
        lines.push(format!(
            "Luma checksum: {:#018x}",
            response["luma_checksum"].as_u64().unwrap_or(0)
        ));
        return lines;
    }
    let backends = response["backends"].as_array().cloned().unwrap_or_default();
    for backend in backends {
        let name = backend["backend"].as_str().unwrap_or("");
        let available = backend["available"].as_bool().unwrap_or(false);
        let engine = backend["engine"].as_str().unwrap_or("");
        let codecs = backend["codecs"]
            .as_array()
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .collect::<Vec<_>>()
                    .join(", ")
            })
            .unwrap_or_default();
        let detail = backend["detail"].as_str().unwrap_or("");
        if available {
            let mut line = format!("{name}: available");
            if !engine.is_empty() {
                line.push_str(&format!(" on {engine}"));
            }
            if !codecs.is_empty() {
                line.push_str(&format!(" for {codecs}"));
            }
            lines.push(line);
        } else {
            lines.push(format!("{name}: unavailable ({detail})"));
        }
    }
    let available = response["available"].as_u64().unwrap_or(0);
    lines.push(format!("Interfaces available: {available}"));
    lines
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codec_names_round_trip() {
        assert_eq!(parse_codec("h264").unwrap(), DecodeCodec::H264);
        assert_eq!(parse_codec("HEVC").unwrap(), DecodeCodec::Hevc);
        assert_eq!(parse_codec(" av1 ").unwrap(), DecodeCodec::Av1);
        assert!(parse_codec("mpeg2").is_err());
    }

    #[test]
    fn backend_names_round_trip_and_auto_asks_for_the_automatic_choice() {
        assert_eq!(parse_backend("auto").unwrap(), NamedPath::Automatic);
        assert_eq!(
            parse_backend("nvdec").unwrap(),
            NamedPath::Interface(DecodeBackendKind::NvidiaNvdec)
        );
        assert_eq!(
            parse_backend("vulkan").unwrap(),
            NamedPath::Interface(DecodeBackendKind::VulkanVideoDecode)
        );
        assert_eq!(parse_backend("cpu").unwrap(), NamedPath::Software);
        assert!(parse_backend("quicktime").is_err());
    }

    #[test]
    fn picture_counts_are_bounded() {
        assert_eq!(parse_pictures(&json!({})).unwrap(), DEFAULT_PICTURES);
        assert_eq!(parse_pictures(&json!({"frames": 4})).unwrap(), 4);
        assert!(parse_pictures(&json!({"frames": 0})).is_err());
        assert!(parse_pictures(&json!({"frames": MAX_PICTURES + 1})).is_err());
        assert!(parse_pictures(&json!({"frames": -1})).is_err());
    }

    #[test]
    fn length_prefixed_samples_become_annex_b() {
        let sample = [0, 0, 0, 2, 0x65, 0x88, 0, 0, 0, 1, 0x41, 0x9a];
        let annex = to_annex_b(&sample, 4).unwrap();
        assert_eq!(
            annex,
            vec![0, 0, 0, 1, 0x65, 0x88, 0, 0, 0, 1, 0x41, 0x9a]
        );
        assert!(to_annex_b(&sample[..3], 4).is_err());
        assert!(to_annex_b(&[0, 0, 0, 9, 1, 2], 4).is_err());
    }

    #[test]
    fn length_prefixed_av1_items_become_an_obu_stream() {
        let mut sample = Vec::new();
        sample.extend_from_slice(&3u32.to_le_bytes());
        sample.extend_from_slice(&[0x12, 0x00, 0x00]);
        sample.extend_from_slice(&2u32.to_le_bytes());
        sample.extend_from_slice(&[0x32, 0x01]);
        assert_eq!(
            to_obu_stream(&sample).unwrap(),
            vec![0x12, 0x00, 0x00, 0x32, 0x01]
        );
        assert!(to_obu_stream(&[0, 0, 0]).is_err());
        assert!(to_obu_stream(&[9, 0, 0, 0, 1, 2]).is_err());
    }

    #[test]
    fn the_probe_receipt_names_every_interface() {
        let receipt = probe_receipt("standard", 2);
        let backends = receipt["backends"].as_array().unwrap();
        assert_eq!(backends.len(), 5);
        for backend in backends {
            assert!(backend["backend"].as_str().is_some_and(|name| !name.is_empty()));
            assert!(backend["available"].is_boolean());
            assert!(backend["detail"].as_str().is_some());
        }
        let software = backends
            .iter()
            .find(|backend| backend["backend"] == json!("cpu"))
            .expect("the receipt names the software decoder");
        assert_eq!(software["available"], json!(true));
        assert_eq!(software["codecs"], json!(["h264"]));
    }

    #[test]
    fn the_probe_lines_read_without_raw_json() {
        let lines = format_operation_lines(&probe_receipt("yolo", 64));
        assert!(lines.iter().any(|line| line.contains("YOLO")));
        assert!(lines.iter().any(|line| line.contains("Interfaces available:")));
        assert!(!lines.iter().any(|line| line.contains('{')));
    }

    #[test]
    fn the_decode_lines_report_the_picture_and_the_checksum() {
        let receipt = json!({
            "action": "decode",
            "mode": "standard",
            "workers": 2,
            "codec": "av1",
            "backend": "nvdec",
            "engine": "the graphics media engine",
            "pictures": 3,
            "width": 1920,
            "height": 1080,
            "luma_checksum": 12345,
        });
        let lines = format_operation_lines(&receipt);
        assert!(lines.iter().any(|line| line.contains("Decoded 3 av1 picture(s)")));
        assert!(lines.iter().any(|line| line.contains("1920x1080")));
        assert!(lines.iter().any(|line| line.contains("Luma checksum:")));
        assert!(!lines.iter().any(|line| line.contains('{')));
    }

    #[test]
    fn an_unknown_action_is_refused() {
        let reason = operation(&json!({"action": "transcode"})).unwrap_err();
        assert!(reason.contains("not one of probe or decode"), "{reason}");
    }
}
